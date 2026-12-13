"""ZeroDiff hyperparameters, copied verbatim from the official run scripts
(scripts/run_{cub,awa2}_zerodiff_{DRG,DFG}_train.py, commit f34750d), split_percent 100.
Left out on purpose and set by our runner: --dataroot, --manualSeed, --eval_interval, --netR_model_path.
"""

DRG = {
    "CUB": ("--dataset CUB --gzsl --image_embedding res101 --class_embedding sent "
            "--encoded_noise --preprocessing --cuda "
            "--nepoch 300 --ngh 4096 --ndh 4096 --lr 0.0001 --classifier_lr 0.001 --lambda1 10 --critic_iter 5 "
            "--nclass_all 200 --noiseSize 1024 --attSize 1024 --resSize 2048 "
            "--gamma_ADV 1 --gamma_VAE 0.0 --embed_type VA --gamma_recons 1.0 "
            "--n_T 4 --dim_t 1024 --gamma_x0 1.0 --gamma_xt 1.0 --gamma_dist 1.0 "
            "--batch_size 64 --syn_num 300 --split_percent 100"),
    "AWA2": ("--gzsl --encoded_noise --preprocessing --cuda --image_embedding res101 "
             "--class_embedding att --class_embedding_norm --nepoch 300 --ngh 4096 --ndh 4096 --lambda1 10 --critic_iter 5 "
             "--nclass_all 50 --dataset AWA2 --noiseSize 85 --attSize 85 --resSize 2048 "
             "--lr 0.0005 --classifier_lr 0.001 --gamma_recons 1.0 --freeze_dec "
             "--gamma_ADV 10 --gamma_VAE 1.0 --embed_type VA "
             "--n_T 4 --dim_t 85 --gamma_x0 1.0 --gamma_xt 1.0 --gamma_dist 0.0 "
             "--batch_size 64 --syn_num 1800 --split_percent 100"),
}
DFG = {
    "CUB": ("--gzsl --encoded_noise --preprocessing --cuda --image_embedding res101 "
            "--class_embedding sent --nepoch 300 --ngh 4096 --ndh 4096 --lambda1 10 --critic_iter 5 "
            "--nclass_all 200 --dataset CUB "
            "--batch_size 64 --noiseSize 1024 --attSize 1024 --resSize 2048 "
            "--lr 0.0001 --classifier_lr 0.001 --gamma_recons 0.01 --dec_lr 0.0001 "
            "--gamma_ADV 10 --gamma_VAE 1.0 --embed_type VA "
            "--n_T 4 --dim_t 1024 --gamma_x0 1.0 --gamma_xt 1.0 "
            "--gamma_dist 2.0 --factor_dist 1.5 --split_percent 100 --syn_num 1440"),
    "AWA2": ("--gzsl --encoded_noise --preprocessing --cuda --image_embedding res101 "
             "--class_embedding att --class_embedding_norm --nepoch 300 --ngh 4096 --ndh 4096 --lambda1 10 --critic_iter 5 "
             "--nclass_all 50 --dataset AWA2 "
             "--batch_size 64 --noiseSize 85 --attSize 85 --resSize 2048 "
             "--lr 0.0005 --classifier_lr 0.001 --gamma_recons 1.0 --freeze_dec --dec_lr 0.0001 "
             "--gamma_ADV 10 --gamma_VAE 1.0 --embed_type VA "
             "--n_T 4 --dim_t 85 --gamma_x0 1.0 --gamma_xt 1.0 "
             "--split_percent 100 --syn_num 5400 --gamma_dist 5.0 --factor_dist 1.5"),
}
# eval_interval in the official scripts (DRG CUB 1, DRG AWA2 default 1, DFG 5)
EVAL_INTERVAL = {"DRG": 1, "DFG": 5}
# seeds in the official scripts (their-protocol reproduction)
OFFICIAL_SEED = {"CUB": 3483, "AWA2": 9182}
