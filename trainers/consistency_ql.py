from trainers.offline_rl import main


if __name__ == "__main__":
    main(
        default_model="consistency",
        default_algo="ql",
        allow_model_override=False,
        allow_algo_override=False,
    )
