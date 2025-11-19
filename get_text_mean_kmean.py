from __future__ import print_function, absolute_import, division

import os
import time
import math
import datetime
import argparse
import os.path as path
import numpy as np

import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from utils.misc import save_ckpt

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from load_data import generate_dataset
from model.clip_model.model import load_download_clip, Transformer
from reconstruct import IMDbFuse
def parse_args():
    parser = argparse.ArgumentParser(description='PyTorch training script')
    # general parm

    parser.add_argument('--checkpoint', default='./save/text_mean/new/', type=str, help='checkpoint directory')
    parser.add_argument('--n_clusters', default = 10, type = int, help='n_clusters' )
    parser.add_argument('--snapshot', default=1, type=int, help='save models for every # epochs (default: 1)')

    
    # model related parm
    parser.add_argument('-b', '--batch_size', default = 32, type = int, help='batch size' )
    parser.add_argument('-e', '--epochs', default = 1, type = int, help='num of epoch' )
    parser.add_argument('--lr', default = 1e-3, type = float, help='initial learning rate' )
    parser.add_argument('--vis_device', default='0', type=str, help='set visiable device')

    parser.add_argument("--index-file", type=str, default="index.mat")
    parser.add_argument("--caption-file", type=str, default="caption.mat")
    parser.add_argument("--label-file", type=str, default="label.mat")
    parser.add_argument("--image_caption-file", type=str, default="img_caption.mat")
    parser.add_argument("--max-words", type=int, default=32)
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--query-num", type=int, default=5000)
    parser.add_argument("--train-num", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--missing_ratio", type=float, default=0.7)
    parser.add_argument("--missing_type", type=int, default=0)
    parser.add_argument("--dataset", type=str, default="coco", help="choose from [coco, flickr25k, nuswide]")
    parser.add_argument("--clip-path", type=str, default="./cache/ViT-B-32.pt", help="pretrained clip path.")

    args = parser.parse_args()

    return args

def main(args):

    cudnn.benchmark = True
    os.environ["CUDA_VISIBLE_DEVICES"] = args.vis_device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_root_path = "./dataset"
    args.index_file = os.path.join(dataset_root_path, args.dataset, args.index_file)
    args.caption_file = os.path.join(dataset_root_path, args.dataset, args.caption_file)
    args.label_file = os.path.join(dataset_root_path, args.dataset, args.label_file)
    args.img_caption_file = os.path.join(dataset_root_path, args.dataset, args.image_caption_file)
    train_dataset, _, _ = generate_dataset(captionFile=args.caption_file,
                                        indexFile=args.index_file,
                                        imageCaptionFile=args.img_caption_file,
                                        labelFile=args.label_file,
                                        maxWords=args.max_words,
                                        imageResolution=args.resolution,
                                        query_num=args.query_num,
                                        train_num=args.train_num,
                                        seed=args.seed,
                                        missing_ratio=args.missing_ratio,
                                        missing_type=args.missing_type
                                        )
    train_loader = DataLoader(train_dataset, batch_size = 128, shuffle = True, num_workers=4, pin_memory=True)

    #creat model 
    print('==> model creating....')
    clip, clip_info = load_download_clip(args.clip_path)
    extractor1 = clip
    extractor2 = clip

    image_text_extractor = IMDbFuse(extractor1, extractor2, extractor_grad=False).to(device)
    ckpt_dir_path = path.join(args.checkpoint)
    if not path.exists(ckpt_dir_path):
        os.makedirs(ckpt_dir_path)
        print('==> Making checkpoint dir: {}'.format(ckpt_dir_path))

    
    final_mean = list()

    print('start training')
    for epoch in range(args.epochs):
        # Train for one epoch
        text_mean = torch.randn(32,128, 512).to(device)
        text_mean = train(train_loader, image_text_extractor, text_mean, device)
        final_mean.append(text_mean[1:,:])
    
    kmeans = KMeans(n_clusters=args.n_clusters, random_state=0).fit(final_mean[0].cpu().numpy())
    new_mean = kmeans.cluster_centers_

    save_path = path.join(ckpt_dir_path, 'text_mean_' + str(args.per_class_num*10)+'.npy')
    print(new_mean.shape)
    np.save(save_path, new_mean)
    print('done save!!!')



def train(train_loader, model, text_mean,device):
    ''' train one epoch'''

    torch.set_grad_enabled(False)
    model.eval()

    for i, batch in enumerate(train_loader):
        '''
        images = batch[0].to(device)
        texts = batch[1].to(device)
        labels = batch[2].to(device)
        '''
        images = batch[0].float().to(0, non_blocking=True)
        labels = batch[3].float().to(0, non_blocking=True)
        texts = batch[1].to(0, non_blocking=True)
        key_padding_mask = batch[2].to(0, non_blocking=True)
        print("images",images.shape,'\n',labels.shape,'\n',texts.shape,'\n',key_padding_mask.shape)
        
        feature = model(images, text=texts, mode='one',key_padding_mask=key_padding_mask)
        print("text_mean.shape=",text_mean.shape)
        print("feature=",feature.shape)
        text_mean = torch.cat([text_mean, feature], dim=0)

    return text_mean







if __name__ == '__main__':
    main(parse_args())