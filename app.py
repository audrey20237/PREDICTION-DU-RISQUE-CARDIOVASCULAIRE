import streamlit as st 
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt 
import pickle

# Configuration de la page 
df = pd.read_csv("high.csv")
st.set_page_config(page_title="Risque Cardiovasculaire", page_icon="❤️", layout="wide")
# Dashbord title
st.title('Risque Cardiovasculaire')

# Chargement des données et du modèle
@st.cache_data
def charger_donnees():
    data = pd.read_csv('high.csv')
    data = data.dropna()
    return data

@st.cache_resource
def charger_modele():
    model  = pickle.load(open('classifier.pkl', 'rb'))
    scaler = pickle.load(open('scaler.pkl', 'rb'))
    return model, scaler

data = charger_donnees()
model, scaler = charger_modele()

# MENU DE NAVIGATION
st.sidebar.title("Navigation")
section = st.sidebar.radio("Aller à :", [
    "📋 Avant-propos",
    "🔍 Exploration des données",
    "📊 Visualisation",
    "🤖 Prédiction"
])

# SECTION 1 : AVANT-PROPOS
if section == "📋 Avant-propos":

    st.title("❤️ Prédiction du Risque Cardiovasculaire")
    st.markdown("---")

    st.header("👤 Présentation")
    st.markdown("""
    **Auteur :** NKE ATANGANA
    **Projet :** Machine Learning — L3
    **Modèle utilisé :** Kernel SVM (Support Vector Machine)
    """)

    st.markdown("---")
    st.header("📌 Contexte")
    st.markdown("""
    Les maladies cardiovasculaires représentent l'une des principales causes de mortalité dans le monde.
    La détection précoce des patients à risque est un enjeu majeur de santé publique.

    Dans ce projet, nous utilisons un jeu de données médical contenant des informations sur
    **4240 patients** (âge, tension artérielle, cholestérol, tabagisme, diabète, IMC, etc.)
    afin de prédire si un patient présente un **risque cardiovasculaire élevé**.
    """)

    st.markdown("---")
    st.header("🧠 Le modèle : Kernel SVM")
    st.markdown("""
    Le **SVM (Support Vector Machine)** est un algorithme de classification qui cherche
    la meilleure frontière pour séparer deux classes (ici : risque / pas de risque).

    Le **Kernel RBF** permet au modèle de gérer des données non linéairement séparables
    en les projetant dans un espace de dimension supérieure.

    **Performances obtenues :**
    - ✅ Accuracy : **91%** sur les données d'entraînement
    - ✅ Données normalisées avec StandardScaler avant l'entraînement
    """)

# SECTION 2 : EXPLORATION DES DONNÉES
elif section == "🔍 Exploration des données":

    st.title("🔍 Exploration des données")
    st.markdown("---")

    # Résumé rapide 
    st.header("📌 Résumé du dataset")

    col1, col2, col3 = st.columns(3)
    col1.metric("Nombre total de patients", len(data))
    col2.metric("Patients à risque (Risk=1)", int(data['Risk'].sum()))
    col3.metric("Patients sans risque (Risk=0)", int((data['Risk'] == 0).sum()))

    st.markdown("---")

    # Aperçu du dataset 
    st.header("👀 Aperçu du dataset")
    st.dataframe(data.head(10))

    st.markdown("---")

    # Statistiques descriptives 
    st.header("📈 Statistiques descriptives")
    st.dataframe(data.describe().round(2))

    st.markdown("---")

    #  Valeurs manquantes 
    st.header("🔎 Valeurs manquantes (avant nettoyage)")
    valeurs_manquantes = pd.DataFrame({
        'Colonne': ['cigsPerDay', 'BPMeds', 'totChol', 'BMI', 'heartRate', 'glucose'],
        'Valeurs manquantes': [29, 53, 50, 19, 1, 388]
    })
    st.dataframe(valeurs_manquantes)
    st.info("Ces valeurs manquantes ont été supprimées avec dropna(). Il reste **3751 patients** après nettoyage.")

# SECTION 3 : VISUALISATION
elif section == "📊 Visualisation":

    st.title("📊 Visualisation des données")
    st.markdown("---")

    # Distribution de Risk 
    st.header("Distribution de la variable cible (Risk)")

    fig, ax = plt.subplots(figsize=(5, 4))
    data['Risk'].value_counts().plot(kind='bar', color=['green', 'red'], ax=ax)
    ax.set_title('Distribution de Risk')
    ax.set_xlabel('Risk (0 = pas de risque, 1 = risque élevé)')
    ax.set_ylabel('Nombre de patients')
    ax.set_xticklabels(['Pas de risque (0)', 'Risque élevé (1)'], rotation=0)
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    #  Distribution de l'âge selon Risk 
    st.header("Distribution de l'âge selon le risque")

    fig, ax = plt.subplots(figsize=(7, 4))
    data[data['Risk'] == 0]['age'].hist(alpha=0.6, color='green', label='Pas de risque', ax=ax)
    data[data['Risk'] == 1]['age'].hist(alpha=0.6, color='red', label='Risque élevé', ax=ax)
    ax.set_title("Distribution de l'âge selon Risk")
    ax.set_xlabel('Âge')
    ax.set_ylabel('Nombre de patients')
    ax.legend()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # Matrice de corrélation 
    st.header("Matrice de corrélation")

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(data.corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
    ax.set_title('Matrice de corrélation')
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

# SECTION 4 : PRÉDICTION
elif section == "🤖 Prédiction":

    st.title("🤖 Prédiction du risque cardiovasculaire")
    st.markdown("Remplissez les informations du patient puis cliquez sur **Prédire**.")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        male          = st.selectbox("Sexe", [0, 1], format_func=lambda x: "Femme" if x == 0 else "Homme")
        age           = st.slider("Âge", 32, 70, 49)
        currentSmoker = st.selectbox("Fumeur actuel ?", [0, 1], format_func=lambda x: "Non" if x == 0 else "Oui")
        cigsPerDay    = st.number_input("Cigarettes par jour", 0.0, 70.0, 0.0)
        BPMeds        = st.selectbox("Médicaments tension ?", [0, 1], format_func=lambda x: "Non" if x == 0 else "Oui")
        diabetes      = st.selectbox("Diabétique ?", [0, 1], format_func=lambda x: "Non" if x == 0 else "Oui")

    with col2:
        totChol   = st.number_input("Cholestérol total (mg/dL)", 100.0, 600.0, 237.0)
        sysBP     = st.number_input("Tension systolique (mmHg)", 80.0, 300.0, 132.0)
        diaBP     = st.number_input("Tension diastolique (mmHg)", 40.0, 150.0, 83.0)
        BMI       = st.number_input("IMC (kg/m²)", 10.0, 60.0, 26.0)
        heartRate = st.number_input("Fréquence cardiaque (bpm)", 40.0, 150.0, 75.0)
        glucose   = st.number_input("Glycémie (mg/dL)", 40.0, 400.0, 82.0)

    st.markdown("---")

    if st.button("🔍 Prédire le risque", use_container_width=True):

        donnees = np.array([[male, age, currentSmoker, cigsPerDay,
                             BPMeds, diabetes, totChol, sysBP,
                             diaBP, BMI, heartRate, glucose]])

        donnees_normalisees = scaler.transform(donnees)
        prediction = model.predict(donnees_normalisees)[0]

        st.subheader("Résultat")

        if prediction == 1:
            st.error("⚠️ Risque cardiovasculaire ÉLEVÉ")
            st.markdown("Ce patient présente un risque cardiovasculaire élevé. Une consultation médicale est recommandée.")
        else:
            st.success("✅ Pas de risque cardiovasculaire élevé")
            st.markdown("Ce patient ne présente pas de risque cardiovasculaire élevé selon le modèle.")
        st.balloons()

st.markdown("---")
st.caption("Modèle : Kernel SVM (RBF) | Dataset : High.csv| Projet ML L3 — NKE ATANGANA")


