python ge_data/build_fwm_dataset.py \
    --input-jsonl data/xlife.jsonl \
    --output-pt encoded_data/dataset.pt \
    --chunk-transitions 256 \
    --vision-model /home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/world_model/encoders/action_encoder/models/sft_model \
    --vae-config /home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/world_model/mywm/food_encoder/vae/configs/vae.yaml \
    --vae-checkpoint /home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/world_model/encoders/action_encoder/logs/VanillaVAE/version_10/checkpoints/last.ckpt \
    --device cuda \
    --temp-dir /temp/resized_images
