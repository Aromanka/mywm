python test_wm_2.py \
    --jsonl /home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/world_model/encoders/action_encoder/data/jsonl_data/xlifedata_所有餐食_v19_fixed.jsonl \
    --checkpoint checkpoints/v1/wm_final.pt \
    --output-dir logs \
    --num-samples 3 \
    --horizon 32 \
    --vision-model /home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/world_model/encoders/action_encoder/models/sft_model \
    --device cuda \
    --save-csv