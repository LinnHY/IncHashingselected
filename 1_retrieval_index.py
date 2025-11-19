import shutil
import scipy.io as scio
import copy
from model.clip_model.simple_tokenizer import SimpleTokenizer
import os
import numpy as np
from torch.utils.data import Dataset
import torch
from PIL import Image
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
import random
import nltk
from nltk.corpus import wordnet
from nltk.tokenize import word_tokenize


# 函数来获取一个词的同义词
def get_synonyms(word):
    synonyms = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            synonym = lemma.name().replace("_", "").replace("noun", "").replace("verb", "").replace("adj", "").replace(
                "adv", "")
            synonyms.add(synonym)
    return list(synonyms)


# 函数来替换文本中的词为同义词
def synonym_replacement(text, p=1.):
    words = word_tokenize(text)
    new_words = []

    for word in words:
        # 跳过标点符号和停用词
        if word.lower() in set(nltk.corpus.stopwords.words('english')):
            new_words.append(word)
            continue

        # 随机决定是否替换这个词
        if random.random() < p:
            synonyms = get_synonyms(word)
            if synonyms:
                # 随机选择一个同义词替换当前词
                new_word = random.choice(synonyms)
                new_words.append(new_word)
            else:
                new_words.append(word)
        else:
            new_words.append(word)

    return ' '.join(new_words)


class BaseDataset(Dataset):
    def __init__(self,
                 captions: dict,
                 indexs: dict,
                 labels: dict,
                 img_captions: dict,
                 single_missing_types,
                 is_train=True,
                 tokenizer=SimpleTokenizer(),
                 maxWords=32,
                 imageResolution=224,
                 noise_ratio=0.,
                 noise_file="-",
                 ):
        # 根据噪声率打乱训练数据的部分对应关系
        length = len(captions)
        self.t2i_index = np.arange(0, length)
        self.is_train = is_train
        if is_train:
            noise_length = int(noise_ratio * length)
            self._t2i_index = copy.deepcopy(self.t2i_index)
            if os.path.exists(noise_file):
                self.t2i_index = np.load(noise_file)
            else:
                idx_list = [i for i in range(length)]
                np.random.seed(1)
                random.shuffle(idx_list)
                shuffle_index = self.t2i_index[idx_list[:noise_length]]
                np.random.seed(1)
                np.random.shuffle(shuffle_index)
                self.t2i_index[idx_list[:noise_length]] = shuffle_index

            self.corr_labels = np.ones(length, dtype="int")
            self.corr_labels[self._t2i_index != self.t2i_index] = 0

        self.captions = captions
        self.img_captions = img_captions
        self.indexs = indexs
        self.labels = labels
        self.maxWords = maxWords
        self.tokenizer = tokenizer
        self.single_missing_types = single_missing_types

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

    def _load_image(self, image_path) -> torch.Tensor:
        # image_path = self.indexs[index].strip()
        if image_path == '':
            # 创建一个1280x1280x3的固定图像,像素值全部为1
            # image = Image.new('RGB', (224, 224))
            image = Image.fromarray(np.uint8(255 * np.ones((224, 224, 3))))
        else:
            image = Image.open(image_path).convert("RGB")
        image = self.transform(image)
        return image

    def _tokenize(self, captions):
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
        return caption, key_padding_mask

    def _load_label(self, index: int) -> torch.Tensor:
        label = self.labels[index]
        label = torch.from_numpy(label)
        return label

    def _extract_quoted_sentences(self, text):
        result = ''
        is_quoted = False
        text_iter = iter(text)
        for char in text_iter:
            if char == '*':
                is_quoted = not is_quoted
                next(text_iter)
            elif is_quoted:
                result += char
        return result

    def get_all_label(self):
        labels = torch.zeros([self.__length, len(self.labels[0])], dtype=torch.int64)
        for i, item in enumerate(self.labels):
            labels[i] = torch.from_numpy(item)
        return labels

    def at(self, index):
        return self.indexs[index], self.captions[index], self.labels[index]

    def __getitem__(self, index):
        text = self.captions[self.t2i_index[index]]
        image_path = self.indexs[index].strip()
        img_caption_text = self.img_captions[index]
        # 缺失文本
        if self.single_missing_types[self.t2i_index[index]] == 0:
            text = ''
        # 缺失图像
        elif self.single_missing_types[index] == 1:
            image_path = ''
            img_caption_text = synonym_replacement(text)

        image = self._load_image(image_path)
        caption, key_padding_mask = self._tokenize(text)
        label = self._load_label(index)
        img_caption, key_padding_mask_cap = self._tokenize(img_caption_text)
        return image, caption, key_padding_mask, label, index, img_caption, key_padding_mask_cap, \
               self.single_missing_types[index]


def split_data(captions, indexs, labels, img_captions, query_num, train_num, seed=1, missing_ratio=0., missing_type=0):
    np.random.seed(1)  # fixed to 1 for all experiments.

    random_index = np.random.permutation(range(len(indexs)))
    query_index = random_index[: query_num]
    train_index = random_index[query_num: query_num + train_num]
    retrieval_index = random_index[query_num:]

    query_indexs = indexs[query_index]
    query_captions = captions[query_index]
    query_labels = labels[query_index]
    query_img_captions = img_captions[query_index]
    query_single_missing_types = np.full(query_num, 3)

    train_indexs = indexs[train_index]
    train_captions = captions[train_index]
    train_labels = labels[train_index]
    train_img_captions = img_captions[train_index]

    train_single_missing_types = np.full(train_num, 3)
    # incomplete
    if missing_ratio > 0:
        train_len = len(train_indexs)
        if missing_type == 2:
            missing_num = int(train_len * missing_ratio / 2)
            np.random.seed(1)
            drop_index = np.random.choice(train_len, missing_num, replace=False)
            mid = len(drop_index) // 2
            drop_index0 = drop_index[:mid]
            drop_index1 = drop_index[mid:]
            # train_indexs[drop_index1] = 'none'
            # train_img_captions[drop_index1] = ''
            # train_captions[drop_index0] = ''
            train_single_missing_types[drop_index0] = 0
            train_single_missing_types[drop_index1] = 1
        if missing_type == 1:
            missing_num = int(train_len * missing_ratio)
            np.random.seed(1)
            drop_index = np.random.choice(train_len, missing_num, replace=False)
            # train_indexs[drop_index] = 'none'
            # train_img_captions[drop_index] = ''
            train_single_missing_types[drop_index] = 1
        if missing_type == 0:
            missing_num = int(train_len * missing_ratio)
            np.random.seed(1)
            drop_index = np.random.choice(train_len, missing_num, replace=False)
            # train_captions[drop_index] = ''
            train_single_missing_types[drop_index] = 0

    retrieval_indexs = indexs[retrieval_index]
    retrieval_captions = captions[retrieval_index]
    retrieval_labels = labels[retrieval_index]
    retrieval_img_captions = img_captions[retrieval_index]
    retrieval_single_missing_types = np.full(len(indexs) - query_num, 3)

    split_indexs = (query_indexs, train_indexs, retrieval_indexs)
    split_captions = (query_captions, train_captions, retrieval_captions)
    split_labels = (query_labels, train_labels, retrieval_labels)
    split_img_captions = (query_img_captions, train_img_captions, retrieval_img_captions)
    split_single_missing_types = (
        query_single_missing_types, train_single_missing_types, retrieval_single_missing_types)

    return split_indexs, split_captions, split_labels, split_img_captions, split_single_missing_types


def generate_dataset(captionFile: str,
                     indexFile: str,
                     labelFile: str,
                     img_captionFile: str,
                     maxWords=32,
                     imageResolution=224,
                     query_num=2000,
                     train_num=10000,
                     seed=1,
                     noise_ratio=0.,
                     missing_ratio=0,
                     missing_type=3,
                     ):
    captions = scio.loadmat(captionFile)["text"]
    indexs = scio.loadmat(indexFile)["index"]
    labels = scio.loadmat(labelFile)["label"]
    img_captions = scio.loadmat(img_captionFile)["caption"]

    split_indexs, split_captions, split_labels, split_img_captions, split_single_missing_types \
        = split_data(captions, indexs, labels, img_captions, query_num=query_num, train_num=train_num, seed=seed,
                     missing_ratio=missing_ratio, missing_type=missing_type)
    query_data = BaseDataset(captions=split_captions[0], indexs=split_indexs[0], labels=split_labels[0],
                             img_captions=split_img_captions[0], single_missing_types=split_single_missing_types[0],
                             maxWords=maxWords, imageResolution=imageResolution, is_train=False)
    train_data = BaseDataset(captions=split_captions[1], indexs=split_indexs[1], labels=split_labels[1],
                             img_captions=split_img_captions[1], single_missing_types=split_single_missing_types[1],
                             maxWords=maxWords, imageResolution=imageResolution, noise_ratio=noise_ratio, )
    retrieval_data = BaseDataset(captions=split_captions[2], indexs=split_indexs[2], labels=split_labels[2],
                                 img_captions=split_img_captions[2], single_missing_types=split_single_missing_types[2],
                                 maxWords=maxWords, imageResolution=imageResolution, is_train=False)

    return train_data, query_data, retrieval_data


method = 'Inc-hashing'
k_bits = '16'
noisy = 0
missing = 2
max_words = 64
inpath = os.path.join("RESULT_MITH_MIMIC/MIMIC_16/2025-07-22_12-48-22_mt=2_formal-MIMIC-16-7-2/PR_curve/MITH-MIMIC-16.mat")


# args = get_args()
dataset_root_path = './dataset'
dataset = 'MIMIC'                     # !!!!!!!!!!!!!!!! dataset !!!!!!!!!!!!!!!

index_file = 'index.mat'
caption_file = 'text.mat'
label_file = 'label.mat'
img_caption_file = 'caption.mat'

index_file = os.path.join(dataset_root_path, dataset, index_file)
caption_file = os.path.join(dataset_root_path, dataset, caption_file)
label_file = os.path.join(dataset_root_path, dataset, label_file)
img_caption_file = os.path.join(dataset_root_path, dataset, img_caption_file)

_, query_data, retrieval_data = generate_dataset(captionFile=caption_file,
                                                 indexFile=index_file,
                                                 labelFile=label_file,
                                                 img_captionFile=img_caption_file,
                                                 maxWords=max_words,
                                                 imageResolution=224,
                                                 query_num=2000,
                                                 train_num=10000,
                                                 seed=1,
                                                 noise_ratio=0,
                                                 missing_ratio=0
                                                 )

query_labels = query_data.get_all_label().float()
retrieval_labels = retrieval_data.get_all_label().float()

mat_file = scio.loadmat(inpath)
q_img = torch.from_numpy(mat_file['q_img'])
q_txt = torch.from_numpy(mat_file['q_txt'])
r_img = torch.from_numpy(mat_file['r_img'])
r_txt = torch.from_numpy(mat_file['r_txt'])
q_l = torch.from_numpy(mat_file['q_l'])
r_l = torch.from_numpy(mat_file['r_l'])


def calc_hamming_dist(B1, B2):
    q = B2.shape[1]
    if len(B1.shape) < 2:
        B1 = B1.unsqueeze(0)
    distH = 0.5 * (q - B1.mm(B2.t()))
    return distH


def label2str(label):
    res = ''
    for i, l in enumerate(label):
        l = int(l)
        if l:
            res += str(int(i)) + ','
    return res[:-1]


def save_topk_ori(qB, rB, query_label, retrieval_label, k=10, i2t=True):
    global query_data, retrieval_data
    num_query = query_label.shape[0]

    for i in range(num_query):
        hamm = calc_hamming_dist(qB[i, :], rB)
        _, ind = torch.sort(hamm)
        ind.squeeze_()

        topk_indices = ind[:k]
        # topk_labels = retrieval_label[topk_indices]
        gnd = (query_label[i].unsqueeze(0).mm(retrieval_label.t()) > 0).type(torch.float).squeeze()
        gnd_i = gnd[topk_indices]

        if gnd_i.sum() != 7:
            continue

        q = query_data.at(i)
        # outpath = os.path.join(f'./visualization/output/{dataset}/{missing}','index_' + str(i))
        # ==== 改动开始 ====
        # 定义更清晰的输出层级： ./visualization/output/{dataset}/missing_{missing}/index_{i}
        out_root = os.path.join('./visualization/output', dataset, f'k{k_bits}',f'missing_{missing}')  # ← 改动
        outpath = os.path.join(out_root, f'index_{i}')  # ← 改动
        # ==== 改动结束 ====


        if not os.path.exists(outpath):
            os.makedirs(outpath)

        if i2t:
            img_name = f'l_{label2str(q[2])}.png'
            shutil.copy(q[0].strip(), os.path.join(outpath, img_name))
            for r_i, r_index in enumerate(topk_indices):
                if r_index == 87285:
                    break
                r = retrieval_data.at(r_index)
                with open(os.path.join(outpath, f'r_text.txt'), 'a') as f:
                    f.writelines(r[1].strip() + f' gnd({str(int(gnd_i[r_i]))}),l({label2str(r[2])})\n')

        else:
            text_name = f'l({label2str(q[2])}).txt'
            with open(os.path.join(outpath, text_name), 'w') as f:
                f.writelines(q[1].strip())

            r_img_dir_path = os.path.join(outpath, 'retrievaled_image')
            if not os.path.exists(r_img_dir_path):
                os.makedirs(r_img_dir_path)
            for r_i, r_index in enumerate(topk_indices):
                if r_index == 87285:
                    break
                r = retrieval_data.at(r_index)
                img_name = f'No({r_i}),gnd({str(int(gnd_i[r_i]))}),l({label2str(r[2])}).png'
                shutil.copy(r[0].strip(), os.path.join(r_img_dir_path, img_name))

def save_topk(qB, rB, query_label, retrieval_label, k=10, i2t=True):
    global query_data, retrieval_data
    num_query = query_label.shape[0]

    for i in range(num_query):
        hamm = calc_hamming_dist(qB[i, :], rB)
        _, ind = torch.sort(hamm)
        ind.squeeze_()

        topk_indices = ind[:k]
        # topk_labels = retrieval_label[topk_indices]
        gnd = (query_label[i].unsqueeze(0).mm(retrieval_label.t()) > 0).type(torch.float).squeeze()
        gnd_i = gnd[topk_indices]

        if gnd_i.sum() != 7:
            continue

        q = query_data.at(i)
        # outpath = os.path.join(f'./visualization/output/{dataset}/{missing}','index_' + str(i))
        # ==== 改动开始 ====
        # 定义更清晰的输出层级： ./visualization/output/{dataset}/missing_{missing}/index_{i}
        out_root = os.path.join('./visualization/output', dataset, f'k{k_bits}',f'missing_{missing}')  # ← 改动
        outpath = os.path.join(out_root, f'index_{i}')  # ← 改动
        # ==== 改动结束 ====


        if not os.path.exists(outpath):
            os.makedirs(outpath)

        retrieval_size = min(len(retrieval_data.indexs),
                             len(retrieval_data.captions),
                             len(retrieval_data.labels))

        if i2t:
            img_name = f'l_{label2str(q[2])}.png'
            shutil.copy(q[0].strip(), os.path.join(outpath, img_name))

            for r_i, r_index in enumerate(topk_indices):
                # 转成 int，兼容 tensor / numpy 标量
                try:
                    r_index = int(r_index)
                except Exception:
                    r_index = int(getattr(r_index, "item", lambda: r_index)())

                # ✅ 合法性检查：越界就跳过
                if r_index < 0 or r_index >= retrieval_size:
                    print(f"[warn] skip illegal index {r_index} (size={retrieval_size})")
                    continue

                r = retrieval_data.at(r_index)
                with open(os.path.join(outpath, 'r_text.txt'), 'a', encoding='utf-8') as f:
                    f.writelines(r[1].strip() + f' gnd({str(int(gnd_i[r_i]))}),l({label2str(r[2])})\n')

        else:
            text_name = f'l({label2str(q[2])}).txt'
            with open(os.path.join(outpath, text_name), 'w', encoding='utf-8') as f:
                f.writelines(q[1].strip())

            r_img_dir_path = os.path.join(outpath, 'retrievaled_image')
            if not os.path.exists(r_img_dir_path):
                os.makedirs(r_img_dir_path)

            for r_i, r_index in enumerate(topk_indices):
                try:
                    r_index = int(r_index)
                except Exception:
                    r_index = int(getattr(r_index, "item", lambda: r_index)())

                if r_index < 0 or r_index >= retrieval_size:
                    print(f"[warn] skip illegal index {r_index} (size={retrieval_size})")
                    continue

                r = retrieval_data.at(r_index)
                img_name = f'No({r_i}),gnd({str(int(gnd_i[r_i]))}),l({label2str(r[2])}).png'
                shutil.copy(r[0].strip(), os.path.join(r_img_dir_path, img_name))


# save_topk(q_img, r_img, q_l, r_l, i2t=True)
# save_topk(q_txt, r_txt, q_l, r_l, i2t=False)

save_topk(q_img, r_txt, q_l, r_l, i2t=True)    # 图像查询 → 文本库
save_topk(q_txt, r_img, q_l, r_l, i2t=False)   # 文本查询 → 图像库
