python test_fusion_1.py \
    --model-path checkpoints/fusion_model/fuswm_final.pt \
    --data encoded_data/dataset_all.pt \
    --input-len 288 \
    --pred-len 60 \
    --label-len 24 \
    --num-samples 6