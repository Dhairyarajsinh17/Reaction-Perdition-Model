import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import openai
import os

class ChemistryReactionModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        self.product_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.type_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.catalyst_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False
        self.df = None  # Store dataframe for SMILES lookup
        self.openai_api_key = os.getenv("OPENAI_API_KEY")

    def train(self, training_data, product_labels, type_labels, catalyst_labels, df=None):
        X = self.vectorizer.fit_transform(training_data)
        self.product_model.fit(X, product_labels)
        self.type_model.fit(X, type_labels)
        self.catalyst_model.fit(X, catalyst_labels)
        self.is_trained = True
        self.df = df  # Save dataframe with SMILES columns

    def get_gpt_prediction(self, reactants, reactant_smiles):
        if not self.openai_api_key:
            return "No OpenAI API key found. Please set OPENAI_API_KEY in your environment."
        openai.api_key = self.openai_api_key
        prompt = f"Predict the possible chemical reaction or explanation for the reactants: {reactants} (SMILES: {reactant_smiles})"
        try:
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a chemical reaction expert."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=300
            )
            return response['choices'][0]['message']['content']
        except Exception as e:
            return f"Error: {str(e)}"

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
        reactant_smiles = ""
        product_smiles = ""
        if self.df is not None and "reactant_smiles" in self.df.columns and "product_smiles" in self.df.columns:
            match = self.df[self.df["reactants"] == reactants]
            if not match.empty:
                reactant_smiles = match.iloc[0]["reactant_smiles"]
                product_smiles = match.iloc[0]["product_smiles"]

        # Use GPT for a more accurate description
        gpt_description = self.get_gpt_prediction(reactants, reactant_smiles)

        return {
            "reactants": reactants,
            "products": product,
            "reaction_type": reaction_type,
            "description": gpt_description,
            "catalyst": catalyst,
            "reactant_smiles": reactant_smiles,
            "product_smiles": product_smiles
        }

if __name__ == "__main__":
    df = pd.read_csv("../data/sample_reactions.csv")
    df["catalyst"] = df["catalyst"].fillna("None")
    model = ChemistryReactionModel()
    model.train(df["reactants"], df["products"], df["reaction_type"], df["catalyst"], df=df)
    result = model.predict("H2+O2")
    print("Prediction Result:")
    for key, value in result.items():
        print(f"{key}: {value}")
