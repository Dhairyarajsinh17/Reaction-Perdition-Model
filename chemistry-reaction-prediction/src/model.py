import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from transformers import AutoTokenizer, AutoModel
import torch
import requests

class ChemistryReactionModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        self.product_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.type_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.catalyst_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False
        self.df = None  # Store dataframe for SMILES lookup

        # Load ChemBERTa model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained("seyonec/ChemBERTa-zinc-base-v1")
        self.model = AutoModel.from_pretrained("seyonec/ChemBERTa-zinc-base-v1")

    def train(self, training_data, product_labels, type_labels, catalyst_labels, df=None):
        X = self.vectorizer.fit_transform(training_data)
        self.product_model.fit(X, product_labels)
        self.type_model.fit(X, type_labels)
        self.catalyst_model.fit(X, catalyst_labels)
        self.is_trained = True
        self.df = df  # Save dataframe with SMILES columns

    def predict(self, reactants):
        if not self.is_trained:
            return {
                "reactants": reactants,
                "products": "Model not trained",
                "reaction_type": "Model not trained",
                "description": "Please train the model first.",
                "catalyst": "Palladium on Carbon (Pd/C)",
                "reactant_smiles": "",
                "product_smiles": ""
            }
        X = self.vectorizer.transform([reactants.replace(" ", "")])
        product = self.product_model.predict(X)[0]
        reaction_type = self.type_model.predict(X)[0]
        catalyst = self.catalyst_model.predict(X)[0]
        description = f"Predicted by AI model. Reaction type: {reaction_type}."

        # Try to get SMILES from dataframe
        reactant_smiles = ""
        product_smiles = ""
        if self.df is not None and "reactant_smiles" in self.df.columns and "product_smiles" in self.df.columns:
            match = self.df[self.df["reactants"] == reactants]
            if not match.empty:
                reactant_smiles = match.iloc[0]["reactant_smiles"]
                product_smiles = match.iloc[0]["product_smiles"]

        return {
            "reactants": reactants,
            "products": product,
            "reaction_type": reaction_type,
            "description": description,
            "catalyst": catalyst,
            "reactant_smiles": reactant_smiles,
            "product_smiles": product_smiles
        }

    def get_chemberta_embedding(self, smiles):
        inputs = self.tokenizer(smiles, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model(**inputs)
        # Use the [CLS] token embedding as the molecule representation
        embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
        return embedding
if __name__ == "__main__":
    # Load data
    df = pd.read_csv("../data/sample_reactions.csv")
    df["catalyst"] = df["catalyst"].fillna("None")
    model = ChemistryReactionModel()
    model.train(df["reactants"], df["products"], df["reaction_type"], df["catalyst"], df=df)
    result = model.predict("H2+O2")
    print("Prediction Result:")
    for key, value in result.items():
        print(f"{key}: {value}")

    # Example of using the IBM RXN API
    api_url = "https://rxn.res.ibm.com/rxn/api/api/v1/predictions"
    headers = {"Content-Type": "application/json"}
    data = {"reactants": "CCO.CCBr"}  # Example SMILES

    response = requests.post(api_url, json=data, headers=headers)
    print(response.json())
