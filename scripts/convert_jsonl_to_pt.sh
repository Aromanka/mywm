python ge_data/convert_jsonl_to_dataset.py \
    --input-jsonl data/xlife.jsonl \
    --output-pt encoded_data/dataset.pt \
    --chunk-transitions 256 \
    --stride 256 \
    --future-window-minutes 180