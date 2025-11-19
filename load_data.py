from __future__ import absolute_import
from __future__ import division
from __future__ import unicode_literals
from __future__ import print_function

from model.clip_model.simple_tokenizer import SimpleTokenizer
import os
import numpy as np
import scipy.io as scio

from torch.utils.data import Dataset
import torch
import random
from PIL import Image
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize


class BaseDataset(Dataset):
    def __init__(self,
                 captions: dict,
                 indexs: dict,
                 labels: dict,
                 imgCaption: dict,
                 single_missing_types: dict,
                 is_train=True,
                 tokenizer=SimpleTokenizer(),
                 maxWords=32,
                 imageResolution=224,
                 ):

        self.captions = captions
        self.indexs = indexs
        self.labels = labels
        self.maxWords = maxWords
        self.tokenizer = tokenizer
        self.imgCaption=imgCaption
        self.single_missing_types=single_missing_types
        '''
        for c in range(len(self.captions)):
            if 'birds' in self.captions[c] or 'canada' in self.captions[c] or 'cloudy' in self.captions[c] or 'cold' in self.captions[c] or 'sticker' in self.captions[c]:
                print("self.indexs=",self.indexs[c])
        '''
        for c in range(len(self.indexs)):
            if self.indexs[c]=='/data/lhy/MITH/dataset/CMR_Dataset/MIRFLICKR-25K/MIRFLICKR-25K-all-images/im15935.jpg':
                print(self.captions[c])
                print("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@")
        
        self.transform = Compose([
            Resize(imageResolution, interpolation=Image.BICUBIC),
            CenterCrop(imageResolution),
            ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ]) if is_train else Compose([
            Resize((imageResolution, imageResolution), interpolation=Image.BICUBIC),
            ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])

        self.SPECIAL_TOKEN = {"CLS_TOKEN": "<|startoftext|>", "SEP_TOKEN": "<|endoftext|>",
                              "MASK_TOKEN": "[MASK]", "UNK_TOKEN": "[UNK]", "PAD_TOKEN": "[PAD]"}

        self.__length = len(self.indexs)

    def __len__(self):
        return self.__length

    def _load_image(self, index: int) -> torch.Tensor:
        image_path = self.indexs[index].strip()
        #print(index,"image_path=",image_path)
        #print("self.indexs[index]=",self.indexs[index])
        
        if image_path == 'none':
    
            # ?????280x1280x3????????????1
            image = Image.new('RGB', (224, 224)) 
            image = Image.fromarray(np.uint8(255*np.ones((224,224,3))))
        else:
            image = Image.open(image_path).convert("RGB")
        image = self.transform(image)
        
        return image

    def _load_text(self, index: int):
        captions = self.captions[index]
        single_missing_types=self.single_missing_types[index]
        
        #print("captions=",captions)
        if captions=='':
           captions=self.imgCaption[index]
        
        
        
        
        #print(index,"captions=",captions)
        words = self.tokenizer.tokenize(captions)
        words = [self.SPECIAL_TOKEN["CLS_TOKEN"]] + words
        total_length_with_CLS = self.maxWords - 1
        if len(words) > total_length_with_CLS:
            words = words[:total_length_with_CLS]
        words = words + [self.SPECIAL_TOKEN["SEP_TOKEN"]]
        caption = self.tokenizer.convert_tokens_to_ids(words)
        while len(caption) < self.maxWords:
            caption.append(0)
        caption = torch.tensor(caption)
        key_padding_mask = (caption == 0)
        return caption, key_padding_mask,single_missing_types

    def _load_label(self, index: int) -> torch.Tensor:
        label = self.labels[index]
        label = torch.from_numpy(label)
        return label

    def get_all_label(self):
        labels = torch.zeros([self.__length, len(self.labels[0])], dtype=torch.int64)
        for i, item in enumerate(self.labels):
            labels[i] = torch.from_numpy(item)
        return labels

    def __getitem__(self, index):
        image = self._load_image(index)
        caption, key_padding_mask, single_missing_types= self._load_text(index)
        label = self._load_label(index)
        return image, caption, key_padding_mask, label, index,single_missing_types


def split_data(captions, indexs, labels, imgCaption, query_num, train_num, seed=None,missing_ratio=0.7,missing_type=0):

    np.random.seed(seed=1)  # fixed to 1 for all experiments.

    random_index = np.random.permutation(range(len(indexs)))
    query_index = random_index[: query_num]
    train_index = random_index[query_num: query_num + train_num]
    retrieval_index = random_index[query_num:]

    query_indexs = indexs[query_index]
    #print("query_indexs????",type(query_indexs))
    query_captions = captions[query_index]
    query_labels = labels[query_index]
    query_imgCaption=imgCaption[query_index]
    query_single_missing_types=np.full(query_num,3)
    
    '''
    if missing_ratio > 0:
        query_len = len(query_indexs)
        if missing_type==2:
            missing_num = int(query_len * missing_ratio/2)
            drop_index = np.random.choice(query_len, missing_num, replace=False)
            mid = len(drop_index) // 2
            drop_index0 = drop_index[:mid]
            drop_index1 = drop_index[mid:]
            query_indexs[drop_index1] = 'none'
            query_captions[drop_index0] = ''
            query_single_missing_types[drop_index0]=0
            query_single_missing_types[drop_index1]=1
        if missing_type==1:
            missing_num = int(query_len * missing_ratio)
            drop_index = np.random.choice(query_len, missing_num, replace=False)
            query_indexs[drop_index] = 'none'
            query_single_missing_types[drop_index]=1
        if missing_type==0:
            missing_num = int(query_len * missing_ratio)
            drop_index = np.random.choice(query_len, missing_num, replace=False)
            query_captions[drop_index] = ''
            query_single_missing_types[drop_index]=0
    '''
    
    train_indexs = indexs[train_index]
    train_captions = captions[train_index]
    train_labels = labels[train_index]
    train_imgCaption=imgCaption[train_index]
    train_single_missing_types=np.full(train_num,3)



    
    if missing_ratio > 0:
        train_len = len(train_indexs)
        if missing_type==2:
            missing_num = int(train_len * missing_ratio)
            drop_index = np.random.choice(train_len, missing_num, replace=False)
            mid = len(drop_index) // 2
            drop_index0 = drop_index[:mid]
            drop_index1 = drop_index[mid:]
            train_indexs[drop_index1] = 'none'
            train_captions[drop_index0] = ''
            train_single_missing_types[drop_index0]=0
            train_single_missing_types[drop_index1]=1
        if missing_type==1:
            missing_num = int(train_len * missing_ratio)
            drop_index = np.random.choice(train_len, missing_num, replace=False)
            train_indexs[drop_index] = 'none'
            train_single_missing_types[drop_index]=1
        if missing_type==0:
            missing_num = int(train_len * missing_ratio)
            drop_index = np.random.choice(train_len, missing_num, replace=False)
            train_captions[drop_index] = ''
            train_single_missing_types[drop_index]=0
    
    retrieval_indexs = indexs[retrieval_index]
    retrieval_captions = captions[retrieval_index]
    retrieval_labels = labels[retrieval_index]
    retrieval_imgCaption=imgCaption[retrieval_index]
    retrieval_single_missing_types=np.full(len(indexs)-query_num,3)


    '''
    if missing_ratio > 0:
        retrieval_len = len(retrieval_indexs)
        if missing_type==2:
            missing_num = int(retrieval_len * missing_ratio/2)
            drop_index = np.random.choice(retrieval_len, missing_num, replace=False)
            mid = len(drop_index) // 2
            drop_index0 = drop_index[:mid]
            drop_index1 = drop_index[mid:]
            retrieval_indexs[drop_index1] = 'none'
            retrieval_captions[drop_index0] = ''
            retrieval_single_missing_types[drop_index0]=0
            retrieval_single_missing_types[drop_index1]=1
        if missing_type==1:
            missing_num = int(retrieval_len * missing_ratio)
            drop_index = np.random.choice(retrieval_len, missing_num, replace=False)
            retrieval_indexs[drop_index] = 'none'
            retrieval_single_missing_types[drop_index]=1
        if missing_type==0:
            missing_num = int(retrieval_len * missing_ratio)
            drop_index = np.random.choice(retrieval_len, missing_num, replace=False)
            retrieval_captions[drop_index] = ''
            retrieval_single_missing_types[drop_index]=0
    '''

    split_indexs = (query_indexs, train_indexs, retrieval_indexs)
    split_captions = (query_captions, train_captions, retrieval_captions)
    split_labels = (query_labels, train_labels, retrieval_labels)
    split_imgCaption = (query_imgCaption, train_imgCaption, retrieval_imgCaption)
    split_single_missing_types=(query_single_missing_types,train_single_missing_types,retrieval_single_missing_types)

    return split_indexs, split_captions, split_labels, split_imgCaption,split_single_missing_types


def generate_dataset(captionFile: str,
                     indexFile: str,
                     imageCaptionFile: str,
                     labelFile: str,
                     maxWords=32,
                     imageResolution=224,
                     query_num=2000,
                     train_num=10000,
                     seed=None,
                     missing_ratio=0,
                     missing_type=3
                     ):

    captions = scio.loadmat(captionFile)["caption"]
    indexs = scio.loadmat(indexFile)["index"]
    labels = scio.loadmat(labelFile)["label"]
    imgCaption = scio.loadmat(imageCaptionFile)['img_caption']
    

    split_indexs, split_captions, split_labels, split_imgCaption, split_single_missing_types= split_data(captions, indexs, labels, imgCaption, query_num=query_num, train_num=train_num, seed=seed,missing_ratio=missing_ratio,missing_type=missing_type)

    query_data = BaseDataset(captions=split_captions[0], indexs=split_indexs[0], labels=split_labels[0], imgCaption=split_imgCaption[0],single_missing_types=split_single_missing_types[0],
                             maxWords=maxWords, imageResolution=imageResolution, is_train=False)
    train_data = BaseDataset(captions=split_captions[1], indexs=split_indexs[1], labels=split_labels[1], imgCaption=split_imgCaption[1],single_missing_types=split_single_missing_types[1],
                             maxWords=maxWords, imageResolution=imageResolution)
    retrieval_data = BaseDataset(captions=split_captions[2], indexs=split_indexs[2], labels=split_labels[2], imgCaption=split_imgCaption[2],single_missing_types=split_single_missing_types[2],
                                 maxWords=maxWords, imageResolution=imageResolution, is_train=False)

    return train_data, query_data, retrieval_data

