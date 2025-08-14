def load_data(file_path: str):
    import pandas as pd
    return pd.read_csv(file_path)

def preprocess_reactants(reactants: str) -> list:
    return [reactant.strip() for reactant in reactants.split('+')]

def format_output(prediction: dict) -> str:
    return f"Reaction: {prediction['equation']}\n" \
           f"Chemicals: {', '.join(prediction['chemical_names'])}\n" \
           f"Reaction Type: {prediction['reaction_type']}\n" \
           f"Catalyst: {prediction['catalyst']}\n" \
           f"Mechanism: {prediction['mechanism']}"