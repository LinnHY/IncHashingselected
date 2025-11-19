import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.functions import assign_gpu
import math
import dicmor
from model.clip_model.model import load_download_clip, Transformer


class ResidualMLPs(nn.Module):
    """
    Residual MLPs
    ***D - ***D
    """

    def __init__(self, org_dim, dropout=0., num_layers=2, activation='relu'):
        super().__init__()
        self.num_layers = num_layers

        if activation == 'relu':
            self.activation_layer = nn.ReLU()
        elif activation == 'gelu':
            self.activation_layer = nn.GELU()
        else:
            pass

        self.mlps = nn.ModuleList(nn.Sequential(
            nn.Linear(org_dim, 4 * org_dim),
            self.activation_layer,
            nn.Dropout(p=dropout),
            nn.Linear(4 * org_dim, org_dim),
        ) for i in range(num_layers))

        self.lns = nn.ModuleList(nn.LayerNorm(org_dim) for i in range(num_layers))

    def forward(self, x):
        for i in range(self.num_layers):
            x = x + self.mlps[i](self.lns[i](x))
        return x


class PositionalEncoding(nn.Module):
    """
    Sin-cos position embedding
    LND - LND
    """

    def __init__(self, d_model, dropout=0., max_len=128):
        super(PositionalEncoding, self).__init__()

        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0).transpose(0, 1)  # [max-length, 1, d_model]
        pe = pe / (d_model ** 0.5)  #
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: LND
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class BitwiseHashing(nn.Module):
    """
    Bitwise hashing layer
    KND - NK
    """

    def __init__(self, org_dim, k_bits=32, ):
        super().__init__()
        self.k = k_bits
        self.fc_list = nn.ModuleList(nn.Linear(org_dim, 1) for _ in range(k_bits))

    def forward(self, x):
        # x: KND
        x = [self.fc_list[i](x[i, :, :]) for i in range(self.fc_list.__len__())]
        x = torch.stack(x)  # K,N,1
        x = x.permute(1, 0, 2)  # N,K,1
        x = torch.squeeze(x)  # N,K
        return torch.tanh(x)


class GlobalConceptLearning(nn.Module):
    """
    Concept Learning
    ***D - ***K
    """

    def __init__(self, k_concept, org_dim, dropout=0., activation='relu', res_mlp_layers=0):
        super().__init__()

        if res_mlp_layers != 0:
            self.mlp = ResidualMLPs(org_dim=org_dim, dropout=dropout, num_layers=res_mlp_layers, activation=activation)
        else:
            self.mlp = nn.Identity()

        self.common_concept_embedding = nn.Linear(org_dim, k_concept, bias=False)

    def forward(self, x):
        x = self.mlp(x)
        return x, torch.tanh(self.common_concept_embedding(x))


class LocalizedTokenAggregation(nn.Module):
    def __init__(self, top_k):
        super().__init__()
        self.top_k = top_k

    def my_top_k(self, top_k, x):
        val = torch.topk(x, k=top_k, dim=-1).values
        val_min = torch.min(val, dim=-1).values
        val_min = val_min.unsqueeze(-1).repeat(1, 1, x.shape[2])

        ge_ = torch.ge(x, val_min)  # torch.ge: Compute input >= other

        neg_inf = torch.zeros_like(x)
        neg_inf = neg_inf.fill_(float("-inf"))
        result = torch.where(ge_, x, neg_inf)
        return result

    def gen_top_k_label(self, top_k, x):
        top_k_val_with_neg_inf = self.my_top_k(top_k, x)

        zeros = torch.zeros_like(x)
        ones = torch.ones_like(x)
        pseudo_label = torch.where(top_k_val_with_neg_inf > 0, ones, zeros)

        return pseudo_label, top_k_val_with_neg_inf

    def forward(self, x, token_concept_embedding, key_padding_mask=None):
        # x: LND
        # token_concept_embedding: LNK(K concept)
        # return: KND
        sim = token_concept_embedding.detach()  # no grad need.

        if key_padding_mask is not None:
            # set sim to '-inf' by key padding mask
            key_pad = torch.where(key_padding_mask, float('-inf'), 0.)  # NL
            key_pad = key_pad.unsqueeze(dim=1).repeat(1, sim.shape[2], 1)  # NKL
            key_pad = key_pad.permute(2, 0, 1)  # LNK

            sim += key_pad

        # make neg_value to neg_inf
        neg_inf = torch.zeros_like(sim)
        neg_inf = neg_inf.fill_(float("-inf"))
        sim = torch.where(sim > 0, sim, neg_inf)

        # select top_k for each token
        pseudo_label, sim = self.gen_top_k_label(self.top_k, sim)

        # softmax
        sim = torch.softmax(sim, dim=0)  # sim: LNK
        sim = torch.where(torch.isnan(sim), torch.full_like(sim, 0), sim)  # sim: LNK

        # x: LND
        # sim: LNK
        merge_val = torch.bmm(
            sim.permute(1, 2, 0),  # NKL
            x.permute(1, 0, 2)  # NLD
        )  # NKD
        merge_val = merge_val.permute(1, 0, 2)  # NKD - KND
        return merge_val, pseudo_label  # KND, LNK


class LocalConceptTransforming(nn.Module):
    def __init__(self, clip_embed_dim, k_bits, transformer_layers, dropout, top_k):
        super().__init__()
        self.lta = LocalizedTokenAggregation(top_k=top_k)
        self.position = PositionalEncoding(clip_embed_dim, dropout=dropout, max_len=k_bits)
        self.transformer = Transformer(
            width=clip_embed_dim,
            layers=transformer_layers,
            heads=clip_embed_dim // 64,
        )
        self.hashing = BitwiseHashing(org_dim=clip_embed_dim, k_bits=k_bits)

    def forward(self, x, token_concept_embedding, key_padding_mask=None):
        # x: LND
        # token_concept_embedding: LNK (K concept)
        x, pseudo_label = self.lta(x, token_concept_embedding, key_padding_mask)
        x, _ = self.transformer(self.position(x))
        return self.hashing(x), pseudo_label, x


class HashingModel(nn.Module):
    """
    Hashing model
    """
    def __init__(self, clip_info=None, args=None):
        super().__init__()

        self.k_bits = k_bits = args.k_bits
        self.dropout = dropout = args.dropout
        self.transformer_layers = transformer_layers = args.transformer_layers
        self.activation = activation = args.activation
        self.top_k_label = top_k_label = args.top_k_label
        self.res_mlp_layers = res_mlp_layers = args.res_mlp_layers

        clip_embed_dim = clip_info['embed_dim']

        # share weight.
        self.gcl_i = self.gcl_t = GlobalConceptLearning(k_concept=k_bits, org_dim=clip_embed_dim, dropout=dropout,
                                                        activation=activation, res_mlp_layers=res_mlp_layers)

        self.lct_i = LocalConceptTransforming(clip_embed_dim=clip_embed_dim, k_bits=k_bits,
                                              transformer_layers=transformer_layers, dropout=0,
                                              top_k=top_k_label)
        self.lct_t = LocalConceptTransforming(clip_embed_dim=clip_embed_dim, k_bits=k_bits,
                                              transformer_layers=transformer_layers, dropout=0,
                                              top_k=top_k_label)

        self.img_concept_proj = nn.Linear(clip_embed_dim, clip_embed_dim)
        self.txt_concept_proj = nn.Linear(clip_embed_dim, clip_embed_dim)

    def forward(self, img_tokens, txt_tokens, img_cls, txt_eos, key_padding_mask,loss_rec,log_p_l,log_p_v,entropy_l,entropy_v):
        output_dict = {}

        gcl_i = self.gcl_i
        gcl_t = self.gcl_t
        lct_i = self.lct_i
        lct_t = self.lct_t
        
        res_img_cls, img_cls_hash = gcl_i(img_cls)
        res_txt_cls, txt_cls_hash = gcl_t(txt_eos)

        output_dict['img_cls_hash'] = img_cls_hash
        output_dict['txt_cls_hash'] = txt_cls_hash

        output_dict['res_img_cls'] = F.normalize(res_img_cls, dim=-1)
        output_dict['res_txt_cls'] = F.normalize(res_txt_cls, dim=-1)

        tokens_hash_i, _, trans_tokens_i = lct_i(img_tokens, gcl_i(img_tokens)[1].detach())
        tokens_hash_t, _, trans_tokens_t = lct_t(txt_tokens, gcl_t(txt_tokens)[1].detach(), key_padding_mask)

        output_dict['img_tokens_hash'] = tokens_hash_i
        output_dict['txt_tokens_hash'] = tokens_hash_t

        output_dict['trans_tokens_i'] = F.normalize(self.img_concept_proj(trans_tokens_i), dim=-1)
        output_dict['trans_tokens_t'] = F.normalize(self.txt_concept_proj(trans_tokens_t), dim=-1)

        output_dict['loss_rec'] = loss_rec
        output_dict['log_p_l'] = log_p_l
        output_dict['log_p_v'] = log_p_v
        output_dict['entropy_l'] = entropy_l
        output_dict['entropy_v'] = entropy_v


        return output_dict


class MITH(nn.Module):
    def __init__(self, args=None):
        super(MITH, self).__init__()
        self.args = args
        print('MITH的args=',self.args)
        dicmor_args={'model_name': 'dicmor',
                     'dataset_name': 'mosi',
                     'featurePath': 'dataset/MOSI/aligned_50.pkl',
                     'feature_dims': [512,512],
                     'train_samples': 1284,
                     'num_classes': 3,
                     'language': 'en',
                     'KeyEval': 'Loss',
                     'need_data_aligned': True,
                     'need_model_aligned': True,
                     'early_stop': 10,
                     'use_bert': False,
                     'use_finetune': True,
                     'attn_mask': True,
                     'update_epochs': 8,
                     'attn_dropout_a': 0.2,
                     'attn_dropout_v': 0.0,
                     'relu_dropout': 0.0,
                     'embed_dropout': 0.2,
                     'res_dropout': 0.0,
                     'dst_feature_dim_nheads': [64, 8],
                     'batch_size': self.args.batch_size,
                     'learning_rate': 0.0001,
                     'nlevels': 4,
                     'conv1d_kernel_size_l': 5,
                     'conv1d_kernel_size_a': 5,
                     'conv1d_kernel_size_v': 5,
                     'text_dropout': 0.5,
                     'attn_dropout': 0.3,
                     'output_dropout': 0.5,
                     'grad_clip': 0.6,
                     'patience': 5,
                     'weight_decay': 0.005,
                     'transformers': 'bert',
                     'pretrained': 'bert-base-uncased',
                     'mode': 'train',
                     'mr': 0.1,
                     'model_save_path': 'pt/dicmor-mosi.pth',
                     'device': assign_gpu([0]),
                     'train_mode': 'regression',
                     'feature_T': '', 'feature_A': '',
                     'feature_V': '', 'cur_seed': 1}

        #tfa_args= {'feature_dims': [512,512],'num_classes': 3, 'use_bert': False, 'attn_mask': True, 'relu_dropout': 0.0, 'embed_dropout': 0.2, 'res_dropout': 0.0, 'dst_feature_dim_nheads': [32, 8], 'batch_size': self.args.batch_size, 'nlevels': 4, 'conv1d_kernel_size_l': 5, 'conv1d_kernel_size_a': 5, 'conv1d_kernel_size_v': 5, 'text_dropout': 0.5, 'attn_dropout': 0.3,'attn_dropout_v': 0.0, 'output_dropout': 0.5, 'grad_clip': 0.6, 'patience': 5, 'weight_decay': 0.005, 'transformers': 'bert', 'pretrained': 'bert-base-uncased', 'mode': 'train', 'mr': 0.1, 'train_mode': 'regression'}
        self.dicmor= getattr(dicmor, 'DICMOR')(dicmor_args)
        self.clip, clip_info = load_download_clip(self.args.clip_path)
        self.hash = HashingModel(clip_info=clip_info, args=args)

    def forward(self, image, text, key_padding_mask, single_missing_types):
        #print("MITH's image.shape=", image.shape)  # [batch_size, 3, 224, 224]
        #print("text.shape=", text.shape)  # [batch_size, 64]
        #print("key_padding_mask.shape=", key_padding_mask.shape)  # [batch_size, 64]
        #print("single_missing_types=", single_missing_types.shape) # [batch_size]

        img_tokens, _, img_cls = self.clip.encode_image(image,single_missing_types)
        #print("img_tokens.shape=",img_tokens.shape) # [49, batch_size, 512]
        #print("img_cls.shape=",img_cls.shape) # [batch_size, 512]

        txt_tokens, _, new_key_padding_mask, txt_eos = self.clip.encode_text(text, key_padding_mask)
        #print("txt_tokens.shape=",txt_tokens.shape)# [64, batch_size, 512]
        #print("new_key_padding_mask=",new_key_padding_mask.shape) # [batch_size, 64]
        #print("txt_eos.shape=",txt_eos.shape) # [batch_size, 512]
        
        out_put=self.dicmor(txt_tokens,img_tokens,self.args.missing_type) # ->dicmor.py - forward()
        if self.args.missing_type==1:
            rec_v=out_put['rec_v']
            #print("rec_l=",rec_v.shape) # [batch_size, 64, 60]
            # 线性投影层匹配 rec_v 到 img_tokens 的维度
            projection1 = nn.Linear(60, 512).to(rec_v.device) #28 -> 60
            rec_v = projection1(rec_v)
            #print("before transpose1 : rec_v=", rec_v.shape)  # [batch_size, 64, 512]
            rec_v = rec_v.transpose(1, 2)
            #print("after transpose1 : rec_v=", rec_v.shape)  # [batch_size, 512, 64]
            projection2 = nn.Linear(self.args.batch_size, 49).to(rec_v.device) #[32,49]->[batch_size,49]
            rec_v = projection2(rec_v) #error here
            #print("before transpose2 : rec_v=", rec_v.shape)  #
            rec_v = rec_v.transpose(1, 2) # [128, 49, 512]
            #print("after transpose2 : rec_v=", rec_v.shape)  #
            # 交换img_tokens的前两维
            img_tokens = img_tokens.transpose(0, 1) # [128, 49, 512]
            #print("img_tokens=", img_tokens.shape)  #
            ###遍历single_missing_types，根据不同的缺失情况，更改对应位置的img_tokens和txt_tokens
            for i in range(len(rec_v)):
                if single_missing_types[i] == 1:
                    #print("img_tokens.size()=",img_tokens.size())#([128, 55, 512])
                    #print("rec_v.size()=",rec_v.size())# ([128, 49, 512])
                    img_tokens[i,:rec_v.size(1),:] = rec_v[i] 
                    img_cls[i,:] = torch.mean(rec_v[i], dim=0) # 用序列平均作为img_cls
            # 恢复形状以供后续模型使用  
            img_tokens = img_tokens.transpose(0, 1) # [49, 128, 512]
        elif self.args.missing_type==0:
            rec_l=out_put['rec_l']
            #print("rec_l=",rec_l.shape) # [batch_size,, 32, 45]
            # 线性投影层匹配 rec_l 到 txt_tokens 的维度
            projection1 = nn.Linear(45, 512).to(rec_l.device)
            rec_l = projection1(rec_l)
            #print("rec_l=",rec_l.shape) #  [batch_size, 32, 512]
            # 交换img_tokens的前两维
            txt_tokens = txt_tokens.transpose(0, 1)
            #print("txt_tokens=",txt_tokens.shape) # [batch_size, 64, 512]
            ###遍历single_missing_types，根据不同的缺失情况，更改对应位置的img_tokens和txt_tokens
            for i in range(len(rec_l)):
                if single_missing_types[i] == 0:
                    #print(f"rec_l[{i}].shape = {rec_l[i].shape}") # [32,512](bs = 64,32)
                    #print(f"txt_tokens[{i},:,:].shape = {txt_tokens[i, :, :].shape}") #[64,512](bs = 64,32)
                    txt_tokens[i,:,:] = torch.mean(rec_l[i] + txt_tokens[i,:,:],dim=0)
                    #txt_eos[i,:] = torch.mean(rec_l[i], dim=0) # 用序列平均作为txt_eos
            # 恢复形状以供后续模型使用  
            txt_tokens = txt_tokens.transpose(0, 1) # [32, 128, 512]
            #print("txt_tokens=",txt_tokens.shape)
            #print("txt_eos=",txt_eos.shape)
        elif self.args.missing_type==2:
            rec_v=out_put['rec_v']
            #print("rec_v=",rec_v.shape) # [batch_size, 64, 60]
            # 线性投影层匹配 rec_v 到 img_tokens 的维度
            projection1 = nn.Linear(60, 512).to(rec_v.device) #28 -> 60
            rec_v = projection1(rec_v)
            #print("before transpose1 : rec_v=", rec_v.shape) # [batch_size, 64, 512]
            rec_v = rec_v.transpose(1, 2)
            #print("after transpose1 : rec_v=", rec_v.shape)  # [batch_size, 512, 64]
            projection2 = nn.Linear(rec_v.shape[-1], 49).to(rec_v.device) # [32,49]->[batch_size,49]
            rec_v = projection2(rec_v)
            #print("before transpose2 : rec_v=", rec_v.shape)  # [batch_size, 64, 512]
            rec_v = rec_v.transpose(1, 2) # [128, 49, 512]
            #print("after transpose1 : rec_v=", rec_v.shape)  # [batch_size, 64, 512]
            # 交换img_tokens的前两维
            img_tokens = img_tokens.transpose(0, 1) # [128, 49, 512]
            ###遍历single_missing_types，根据不同的缺失情况，更改对应位置的img_tokens和txt_tokens
            #print("img_tokens=", img_tokens.shape)  #
            rec_l=out_put['rec_l']
            #print("rec_l=", rec_l.shape)  # [batch_size, 32, 512]
            #print("rec_l=",rec_l.shape) # [128, 32, 45]
            # 线性投影层匹配 rec_l 到 txt_tokens 的维度
            projection1 = nn.Linear(45, 512).to(rec_l.device)
            rec_l = projection1(rec_l) #  [128, 32, 512]
            #print("after project : rec_l=", rec_l.shape)  # [batch_size, 32, 512]
            # 交换img_tokens的前两维
            txt_tokens = txt_tokens.transpose(0, 1) # [128, 32, 512]
            #print("after transpose : txt_tokens=", txt_tokens.shape)  # [batch_size, 32, 512]
            for i in range(len(rec_v)):
                if single_missing_types[i] == 1:
                    #print("img_tokens.size()=",img_tokens.size()) #([128, 55, 512])
                    #print("rec_v.size()=",rec_v.size()) # ([128, 49, 512])
                    img_tokens[i,:rec_v.size(1),:] = rec_v[i] 
                    img_cls[i,:] = torch.mean(rec_v[i], dim=0) # 用序列平均作为img_cls
                if single_missing_types[i] == 0:
                    txt_tokens[i,:,:] = torch.mean(rec_l[i] + txt_tokens[i,:,:],dim=0)
            # 恢复形状以供后续模型使用  
            img_tokens = img_tokens.transpose(0, 1) # [49, 128, 512]
            txt_tokens = txt_tokens.transpose(0, 1) # [32, 128, 512]
        
        


        output_dict = self.hash(img_tokens, txt_tokens, img_cls, txt_eos, new_key_padding_mask, out_put['loss_rec'], out_put['log_p_l'], out_put['log_p_v'],out_put['entropy_l'],out_put['entropy_v'])
        return output_dict
