from .data_preparation import prepare_data
from .model_training import train_models
from .model_evaluation import evaluate_models
from .model_artifacts import save_artifacts

def main():
    data = prepare_data()
    trained = train_models(data)
    evaluation = evaluate_models(data, trained)
    save_artifacts(data, trained, evaluation)
    print("\nPART B COMPLETED SUCCESSFULLY")

if __name__ == "__main__":
    main()
