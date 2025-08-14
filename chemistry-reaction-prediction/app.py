import streamlit as st
import pandas as pd
from src.model import ChemistryReactionModel
import os          
import py3Dmol
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem import rdChemReactions  
import pubchempy as pcp
import time
import openai

st.set_page_config(page_title="Chemistry Reaction Predictor", layout="wide")

st.title("Chemistry Reaction Predictor")
# --- Data Validation and Auto-SMILES ---
def name_to_smiles(name):
    try:
        compound = pcp.get_compounds(name, 'name') 
        if compound and compound[0].isomeric_smiles:
            return compound[0].isomeric_smiles
    except Exception:
        pass
    return ""

def is_valid_smiles(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol is not None
    except Exception:
        return False

def smiles_to_name(smiles):
    try:
        compounds = pcp.get_compounds(smiles, 'smiles')
        if compounds and compounds[0].iupac_name:
            return compounds[0].iupac_name
    except Exception:
        pass
    return smiles  # fallback to formula

# --- 3D Structure Viewer ---
def show_3d_structure(smiles, caption="3D Structure"):
    if not smiles or smiles == "nan":
        st.warning(f"No SMILES provided for {caption}.")
        return
    molview = py3Dmol.view(width=300, height=300)
    molview.addModel(smiles, "smi")
    molview.setStyle({'stick': {}})
    molview.zoomTo()
    molview.setBackgroundColor('0x232b4d')
    st.markdown(f"**{caption}:**")
    st.components.v1.html(molview._make_html(), height=320)

# --- Reaction Scheme Viewer ---
def show_reaction_scheme(reactant_smiles, product_smiles):
    # Ensure SMILES are strings and not empty or nan
    if not reactant_smiles or not product_smiles or reactant_smiles.lower() == "nan" or product_smiles.lower() == "nan":
        st.warning("Cannot display reaction scheme: missing SMILES.")
        return
    try:
        reactant_mol = Chem.MolFromSmiles(str(reactant_smiles))
        product_mol = Chem.MolFromSmiles(str(product_smiles))
        if reactant_mol is not None and product_mol is not None:
            img = Draw.MolsToGridImage([reactant_mol, product_mol], legends=["Reactant", "Product"], subImgSize=(200,200))
            st.image(img, caption="Reactant → Product")
        else:
            st.warning("Could not parse SMILES to molecules.")
    except Exception as e:
        st.error(f"Could not draw reaction scheme: {e}")

# --- Load data ---
DATA_PATH = "data/sample_reactions.csv"
df = pd.read_csv(DATA_PATH)
df["catalyst"] = df["catalyst"].fillna("None")
# Ensure SMILES columns are strings and fill NaN with empty string
df["reactant_smiles"] = df["reactant_smiles"].fillna("").astype(str)
df["product_smiles"] = df["product_smiles"].fillna("").astype(str)

# --- Sidebar for adding new reaction ---
st.sidebar.header("Add New Reaction")
with st.sidebar.form("add_reaction"):
    new_reactants = st.text_input("Reactants (e.g. H2+O2)")
    new_products = st.text_input("Products (e.g. H2O)")
    new_type = st.text_input("Reaction Type (e.g. Combination)")
    new_catalyst = st.text_input("Catalyst (e.g. Pt, None)")
    new_reactant_name = st.text_input("Reactant Name (optional)")
    new_reactant_smiles = st.text_input("Reactant SMILES (e.g. [H][H].[O][O])")
    new_product_smiles = st.text_input("Product SMILES (e.g. O)")
    # Auto-generate SMILES if name is given
    if new_reactant_name and not new_reactant_smiles:
        auto_smiles = name_to_smiles(new_reactant_name)
        if auto_smiles:
            st.success(f"Auto-generated SMILES: {auto_smiles}")
            new_reactant_smiles = auto_smiles
        else:
            st.warning("Could not find SMILES for this name.")
    submitted = st.form_submit_button("Add & Retrain")
    if submitted and new_reactants and new_products and new_type and new_reactant_smiles and new_product_smiles:
        if not is_valid_smiles(new_reactant_smiles):
            st.error("Invalid reactant SMILES!")
        elif not is_valid_smiles(new_product_smiles):
            st.error("Invalid product SMILES!")
        else:
            df = pd.concat([df, pd.DataFrame([{
                "reactants": new_reactants.replace(" ", ""),
                "products": new_products,
                "reaction_type": new_type,
                "catalyst": new_catalyst if new_catalyst else "None",
                "reactant_smiles": new_reactant_smiles,
                "product_smiles": new_product_smiles
            }])], ignore_index=True)
            df.to_csv(DATA_PATH, index=False)
            st.sidebar.success("Reaction added! Model will retrain.")

# --- Sidebar for managing reactions ---
st.sidebar.header("Manage Reactions")
df['label'] = df['reactants'] + " → " + df['products']
reaction_list = df['label'].tolist()

if reaction_list:
    selected_label = st.sidebar.selectbox("Select reaction to edit/delete", reaction_list)
    selected_idx = df[df['label'] == selected_label].index[0]
    action = st.sidebar.radio("Action", ["Edit", "Delete"], horizontal=True)
    if action == "Edit":
        edit_reactants = st.sidebar.text_input("Reactants", df.loc[selected_idx, "reactants"])
        edit_products = st.sidebar.text_input("Products", df.loc[selected_idx, "products"])
        edit_type = st.sidebar.text_input("Reaction Type", df.loc[selected_idx, "reaction_type"])
        edit_catalyst = st.sidebar.text_input("Catalyst", df.loc[selected_idx, "catalyst"])
        edit_reactant_smiles = st.sidebar.text_input("Reactant SMILES", df.loc[selected_idx, "reactant_smiles"])
        edit_product_smiles = st.sidebar.text_input("Product SMILES", df.loc[selected_idx, "product_smiles"])
        if st.sidebar.button("Save Changes"):
            df.loc[selected_idx, "reactants"] = edit_reactants
            df.loc[selected_idx, "products"] = edit_products
            df.loc[selected_idx, "reaction_type"] = edit_type
            df.loc[selected_idx, "catalyst"] = edit_catalyst
            df.loc[selected_idx, "reactant_smiles"] = edit_reactant_smiles
            df.loc[selected_idx, "product_smiles"] = edit_product_smiles
            df.drop(columns=["label"], inplace=True)
            df.to_csv(DATA_PATH, index=False)
            st.sidebar.success("Reaction updated! Please refresh the page.")
    elif action == "Delete":
        if st.sidebar.button("Delete Reaction"):
            df = df.drop(selected_idx).reset_index(drop=True)
            df.drop(columns=["label"], inplace=True)
            df.to_csv(DATA_PATH, index=False)
            st.sidebar.success("Reaction deleted! Please refresh the page.")
else:
    st.sidebar.info("No reactions available to manage.")

# --- Train model ---
model = ChemistryReactionModel()
model.train(
    df["reactants"],
    df["products"],
    df["reaction_type"],
    df["catalyst"],
    df=df
)

# --- Main UI ---
col1, col2 = st.columns(2)

with col1:
    st.header("Select Reactants")
    reactant_options = df["reactants"].unique().tolist()
    selected_reactant = st.selectbox("Choose reactants", reactant_options)
    custom_reactant = st.text_input("Or enter custom reactants (e.g. H2+O2)")
    reactants = custom_reactant if custom_reactant else selected_reactant
    if st.button("Predict Reaction"):
        result = model.predict(reactants)
        st.session_state['result'] = result
with col2:
    st.header("Result")
    result_placeholder = st.empty()
    if 'result' in st.session_state:
        result = st.session_state['result']
        # Animation: clear, wait, then show result with fade-in
        result_placeholder.empty()
        time.sleep(0.3)  # Short pause for effect
        with result_placeholder.container():
            st.markdown('<div class="fade-in-result">', unsafe_allow_html=True)
            st.write(f"🔬 **Reactants:** {result['reactants']}  \n*Name:* {result['reactants']}")
            st.write(f"🎯 **Products:** {result['products']}  \n*Name:* {result['products']}")
            st.write(f"⚗️ **Reaction Type:** {result['reaction_type']}")
            st.write(f"📝 **Description:** {result.get('description', '')}")
            st.write(f"🧪 **Catalyst:** {result['catalyst']}")
            if result.get("reactant_smiles"):
                show_3d_structure(result["reactant_smiles"], "Reactant 3D Structure")
            if result.get("product_smiles"):
                show_3d_structure(result["product_smiles"], "Product 3D Structure")
            show_reaction_scheme(result.get("reactant_smiles"), result.get("product_smiles"))
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("Prediction will appear here.")

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #2a003f 0%, #a020f0 100%) !important;
        color: #e0e6ed;
        font-family: 'Segoe UI', 'Roboto', 'Arial', sans-serif;
    }
    /* Futuristic card/box style */
    .stContainer, .stSidebar, .st-bw, .st-cq, .st-cz, .st-dg {
        background: rgba(42, 0, 63, 0.95) !important;
        border-radius: 18px;
        box-shadow: 0 0 24px 4px #a020f066;
        border: 1px solid #a020f066;
    }
    /* Neon purple glowing buttons */
    button, .stButton>button {
        background: #a020f0 !important;
        color: #fff !important;
        border: none !important;
        border-radius: 12px !important;
        box-shadow: 0 0 8px #a020f066, 0 0 2px #fff;
        transition: box-shadow 0.3s, background 0.3s;
        font-weight: bold;
        font-size: 1.1em;
        letter-spacing: 1px;
    }
    button:hover, .stButton>button:hover {
        background: #e040fb !important;
        box-shadow: 0 0 24px 8px #e040fbcc, 0 0 4px #fff;
        color: #fff !important;
    }
    /* Input fields */
    input, textarea, .stTextInput>div>input {
        background: #3d1a4d !important;
        color: #e0e6ed !important;
        border: 1px solid #a020f099 !important;
        border-radius: 8px !important;
    }
    /* Headings */
    h1, h2, h3, h4 {
        color: #a020f0;
        text-shadow: 0 0 8px #a020f088;
    }
    /* Sidebar */
    .stSidebar {
        background: rgba(42, 0, 63, 0.98) !important;
        border-right: 2px solid #a020f033;
    }
    /* Remove Streamlit watermark */
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <style>
    .fade-in-result {
        animation: fadeInScale 0.9s cubic-bezier(.23,1.01,.32,1) forwards, pulseGlow 2s 1.1s 2;
        background: rgba(20,40,80,0.85);
        border-radius: 18px;
        border: 2px solid #1e90ff;
        box-shadow: 0 0 24px 4px #1e90ff55, 0 0 0px #fff;
        padding: 1.5em 1.5em 1em 1.5em;
        margin-bottom: 1em;
    }
    @keyframes fadeInScale {
        0% { opacity: 0; transform: scale(0.95) translateY(40px);}
        80% { opacity: 1; transform: scale(1.03) translateY(0);}
        100% { opacity: 1; transform: scale(1) translateY(0);}
    }
    @keyframes pulseGlow {
        0% { box-shadow: 0 0 24px 4px #1e90ff55, 0 0 0px #fff;}
        50% { box-shadow: 0 0 48px 12px #00c3ffcc, 0 0 8px #fff;}
        100% { box-shadow: 0 0 24px 4px #1e90ff55, 0 0 0px #fff;}
    }
    .fade-in-result strong {
        color: #00c3ff;
        text-shadow: 0 0 8px #1e90ff88;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown("---")
st.caption("Add new reactions from the sidebar and retrain the model instantly!")

class ChemistryReactionModel:
    def __init__(self):
        self.openai_api_key = os.getenv("OPENAI_API_KEY")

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