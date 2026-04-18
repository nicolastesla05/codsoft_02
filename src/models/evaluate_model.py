from sklearn.metrics import classification_report, accuracy_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate(model, X_test, y_test, model_name="Model"):
    print(f"--- Evaluating {model_name} ---")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
    
    print("Accuracy: ", accuracy_score(y_test, y_pred))
    print("ROC-AUC: ", roc_auc_score(y_test, y_proba))
    print("Classification Report:\\n", classification_report(y_test, y_pred))
    
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel('Predicted')
    plt.ylabel('True')
    # Save the figure instead of showing it to avoid blocking issues
    plt.savefig(f"{model_name.replace(' ', '_').lower()}_cm.png")
    plt.close()
