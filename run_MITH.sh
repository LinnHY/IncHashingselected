# Train & MS COCO
# 64 bits
# 32 bits
python main.py --is-train --dataset nuswide --query-num 2100 --train-num 10500 --result-name "RESULT_MITH_NUSWIDE" --k-bits 64 --missing_ratio=0.7 --missing_type=0 --comment 真的new_base64_mt=0 --batch-size=64
python main.py --is-train --dataset nuswide --query-num 2100 --train-num 10500 --result-name "RESULT_MITH_NUSWIDE" --k-bits 64 --missing_ratio=0.7 --missing_type=1 --comment 真的new_base64_mt=1 --batch-size=64



'''
python main.py --is-train --dataset flickr25k --query-num 2000 --train-num 10000 --result-name "RESULT_MITH_FLICKR" --k-bits 16 --missing_ratio=0.7 --missing_type=0 --comment 去除infonce
python main.py --dataset flickr25k --query-num 2000 --train-num 10000 --result-name "RESULT_MITH_FLICKR" --k-bits 32 --missing_ratio=0.7 --missing_type=1
python main.py --dataset flickr25k --query-num 2000 --train-num 10000 --result-name "RESULT_MITH_FLICKR" --k-bits 32 --missing_ratio=0.7 --missing_type=2

python main.py --dataset flickr25k --query-num 2000 --train-num 10000 --result-name "RESULT_MITH_FLICKR" --k-bits 16 --missing_ratio=0.7 --missing_type=0
python main.py --dataset flickr25k --query-num 2000 --train-num 10000 --result-name "RESULT_MITH_FLICKR" --k-bits 16 --missing_ratio=0.7 --missing_type=1
python main.py --dataset flickr25k --query-num 2000 --train-num 10000 --result-name "RESULT_MITH_FLICKR" --k-bits 16 --missing_ratio=0.7 --missing_type=2
'''

'''# Train & MIRFlickr25K
# 64 bits
python main.py --is-train --dataset flickr25k --query-num 2000 --train-num 10000 --result-name "RESULT_MITH_FLICKR" --k-bits 64 --missing_ratio=0.7 --missing_type=1
# 32 bits
python main.py --is-train --dataset flickr25k --query-num 2000 --train-num 10000 --result-name "RESULT_MITH_FLICKR" --k-bits 32 --missing_ratio=0.7 --missing_type=1
# 16 bits
python main.py --is-train --dataset flickr25k --query-num 2000 --train-num 10000 --result-name "RESULT_MITH_FLICKR" --k-bits 16 --missing_ratio=0.7 --missing_type=1

# Test & MIRFlickr25K
# 64 bits
python main.py --dataset flickr25k --query-num 2000 --train-num 10000 --result-name "RESULT_MITH_FLICKR" --k-bits 64 --pretrained=MODEL_PATH
# 32 bits
python main.py --dataset flickr25k --query-num 2000 --train-num 10000 --result-name "RESULT_MITH_FLICKR" --k-bits 32 --pretrained=MODEL_PATH
# 16 bits
python main.py --dataset flickr25k --query-num 2000 --train-num 10000 --result-name "RESULT_MITH_FLICKR" --k-bits 16 --pretrained=MODEL_PATH



# Train & MS COCO
# 64 bits
python main.py --is-train --dataset coco --query-num 5000 --train-num 10000 --result-name "RESULT_MITH_COCO" --k-bits 64
# 32 bits
python main.py --is-train --dataset coco --query-num 5000 --train-num 10000 --result-name "RESULT_MITH_COCO" --k-bits 32
# 16 bits
python main.py --is-train --dataset coco --query-num 5000 --train-num 10000 --result-name "RESULT_MITH_COCO" --k-bits 16

# Test & MS COCO
# 64 bits
python main.py --dataset coco --query-num 5000 --train-num 10000 --result-name "RESULT_MITH_COCO" --k-bits 64 --pretrained=MODEL_PATH
# 32 bits
python main.py --dataset coco --query-num 5000 --train-num 10000 --result-name "RESULT_MITH_COCO" --k-bits 32 --pretrained='MODEL_PATH'
# 16 bits
python main.py --dataset coco --query-num 5000 --train-num 10000 --result-name "RESULT_MITH_COCO" --k-bits 16 --pretrained='MODEL_PATH'



# Train & NUSWIDE
# 64 bits
python main.py --is-train --dataset nuswide --query-num 2100 --train-num 10500 --result-name "RESULT_MITH_NUSWIDE" --k-bits 64
# 32 bits
python main.py --is-train --dataset nuswide --query-num 2100 --train-num 10500 --result-name "RESULT_MITH_NUSWIDE" --k-bits 32
# 16 bits
python main.py --is-train --dataset nuswide --query-num 2100 --train-num 10500 --result-name "RESULT_MITH_NUSWIDE" --k-bits 16

# Test & NUSWIDE
# 64 bits
python main.py --dataset nuswide --query-num 2100 --train-num 10500 --result-name "RESULT_MITH_NUSWIDE" --k-bits 64 --pretrained=MODEL_PATH
# 32 bits
python main.py --dataset nuswide --query-num 2100 --train-num 10500 --result-name "RESULT_MITH_NUSWIDE" --k-bits 32 --pretrained=MODEL_PATH
# 16 bits
python main.py --dataset nuswide --query-num 2100 --train-num 10500 --result-name "RESULT_MITH_NUSWIDE" --k-bits 16 --pretrained=MODEL_PATH
'''

