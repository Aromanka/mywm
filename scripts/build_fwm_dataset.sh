python ge_data/build_fwm_dataset.py \
    --input-jsonl /home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/world_model/encoders/action_encoder/data/jsonl_data/xlifedata_所有餐食_v19_fixed.jsonl \
    --output-pt encoded_data/dataset_2.pt \
    --chunk-transitions 256 \
    --vision-model /home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/world_model/encoders/action_encoder/models/sft_model \
    --device cuda \
    --temp-dir temp/resized_images \
    --pred-dim 5
