python pretrain_wm.py \
    --data encoded_data/dataset_2.pt \
    --output-dir checkpoints/v2 \
    --train-steps 2000 \
    --batch-size 256 \
    --horizon 1 \
    --lr 2e-5 \
    --device cuda \
    --task_name pretrain \
    --downstream_task forecast \
    --is_training 1 \
    --input_len 288 \
    --e_layers 2 \
    --d_layers 1 \
    --enc_in 3 \
    --dec_in 3 \
    --c_out 3 \
    --n_heads 8 \
    --d_model 8 \
    --d_ff 32 \
    --patch_len 2 \
    --stride 2 \
    --head_dropout 0.1 \
    --dropout 0.2 \
    --time_steps 1000 \
    --scheduler cosine \
    --lr_decay 0.94 \
    --learning_rate 0.0005 \
    --batch_size 64 \
    --train_epochs 1 \
    --use_norm 0 \
    --gpu 0



