python build_fwm_dataset.py \
  --input-jsonl input.jsonl \
  --output-pt output.pt \
  --chunk-transitions 256 \
  --vision-model /path/to/vision/model \
  --vae-config /path/to/vae/config.yaml \
  --vae-checkpoint /path/to/vae/checkpoint.ckpt \
  --device cuda \
  --temp-dir /tmp/resized_images
