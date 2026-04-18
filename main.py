import os
from src.data.preprocess import load_data, preprocess_data
from src.models.train_model import train_logistic_regression, train_decision_tree, train_random_forest, save_model
from src.models.evaluate_model import evaluate

def main():
    print("Loading datasets...")
    # Assuming the datasets are in the main project folder
    train_path = "data/fraudTrain.csv"
    test_path = "data/fraudTest.csv"
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print("Data files not found. Ensure 'fraudTrain.csv' and 'fraudTest.csv' are in the current directory.")
        return
        
    train_df = load_data(train_path)
    test_df = load_data(test_path)
    
    print("Pre-processing data...")
    X_train, y_train, encoders, scaler = preprocess_data(train_df, is_train=True)
    X_test, y_test, _, _ = preprocess_data(test_df, is_train=False, encoders=encoders, scaler=scaler)
    
    # Train Logistic Regression
    print("Training Logistic Regression...")
    lr_model = train_logistic_regression(X_train, y_train)
    evaluate(lr_model, X_test, y_test, "Logistic Regression")
    save_model(lr_model, "lr_model.pkl")

    # Train Decision Tree
    print("Training Decision Tree (Max Depth=6)...")
    dt_model = train_decision_tree(X_train, y_train)
    evaluate(dt_model, X_test, y_test, "Decision Tree")
    save_model(dt_model, "dt_model.pkl")
    
    # Train Random Forest
    print("Training Random Forest...")
    rf_model = train_random_forest(X_train, y_train)
    evaluate(rf_model, X_test, y_test, "Random Forest")
    save_model(rf_model, "rf_model.pkl")
    
    print("Model training and evaluation complete.")

if __name__ == "__main__":
    main()
