import streamlit as st
import pandas as pd
import numpy as np
import pulp
import pydeck as pdk

# Page Config & Styling
st.set_page_config(page_title="SkinIO - Connection to Care", layout="wide", page_icon="🩺")

st.markdown("""
    <style>
    .main { background-color: #0f172a; }
    .stMetric { background-color: #1e293b; padding: 15px; border-radius: 10px; border: 1px solid #334155; }
    .card { background-color: #1e293b; padding: 20px; border-radius: 12px; border: 1px solid #334155; margin-bottom: 15px; }
    .badge-primary { background-color: #0284c7; color: white; padding: 4px 10px; border-radius: 6px; font-weight: bold; }
    </style>
""", unsafe_allow_html=True)

st.title("🩺 Connection to Care (C2C) Smart Matchmaker")
st.caption("Automated Network Routing & Patient-to-Clinic Assignment System")

if 'data_generated' not in st.session_state:
    st.session_state.data_generated = False

# Sidebar Inputs
st.sidebar.header("⚙️ Simulation Settings")
num_patients = st.sidebar.slider("Urgent Patients", 10, 150, 50)
num_doctors = st.sidebar.slider("Available Clinics", 5, 30, 15)
seed = st.sidebar.number_input("Random Seed", value=42)

if st.sidebar.button("🚀 Run Matchmaker & Render Network", type="primary"):
    np.random.seed(seed)
    insurances = ['Aetna', 'Cigna', 'BlueCross', 'UnitedHealthcare', 'Medicare']

    patients = pd.DataFrame({
        'Patient_ID': [f"P_{i:03d}" for i in range(num_patients)],
        'lat': np.random.uniform(40.65, 40.85, num_patients),
        'lon': np.random.uniform(-74.05, -73.80, num_patients),
        'Insurance': np.random.choice(insurances, num_patients)
    })

    doctors = pd.DataFrame({
        'Clinic_ID': [f"Clinic_{j:02d}" for j in range(num_doctors)],
        'lat': np.random.uniform(40.65, 40.85, num_doctors),
        'lon': np.random.uniform(-74.05, -73.80, num_doctors),
        'Accepted_Insurances': [
            list(np.random.choice(insurances, np.random.randint(2, 5), replace=False)) 
            for _ in range(num_doctors)
        ],
        'Capacity': np.random.randint(4, 8, num_doctors)
    })

    # Linear Optimization Solver
    prob = pulp.LpProblem("C2C_Matching", pulp.LpMinimize)
    x = pulp.LpVariable.dicts("match", ((i, j) for i in patients.index for j in doctors.index), cat='Binary')

    objective_terms = []
    for i in patients.index:
        for j in doctors.index:
            dist = np.sqrt((patients.loc[i, 'lat'] - doctors.loc[j, 'lat'])**2 + 
                           (patients.loc[i, 'lon'] - doctors.loc[j, 'lon'])**2) * 69
            if patients.loc[i, 'Insurance'] in doctors.loc[j, 'Accepted_Insurances']:
                objective_terms.append(dist * x[i, j])
            else:
                prob += x[i, j] == 0

    prob += pulp.lpSum(objective_terms)

    for i in patients.index:
        prob += pulp.lpSum(x[i, j] for j in doctors.index) == 1

    for j in doctors.index:
        prob += pulp.lpSum(x[i, j] for i in patients.index) <= doctors.loc[j, 'Capacity']

    status = prob.solve(pulp.PULP_CBC_CMD(msg=False))

    if pulp.LpStatus[prob.status] == 'Optimal':
        primary_matches = {}
        for i in patients.index:
            for j in doctors.index:
                if x[i, j].varValue == 1.0:
                    primary_matches[i] = j

        patient_profiles = []
        network_arcs = []

        for i in patients.index:
            p_rec = patients.loc[i]
            compat_clinics = []
            
            for j in doctors.index:
                d_rec = doctors.loc[j]
                if p_rec['Insurance'] in d_rec['Accepted_Insurances']:
                    dist = np.sqrt((p_rec['lat'] - d_rec['lat'])**2 + (p_rec['lon'] - d_rec['lon'])**2) * 69
                    compat_clinics.append({
                        'Clinic_ID': d_rec['Clinic_ID'],
                        'Clinic_Lat': d_rec['lat'],
                        'Clinic_Lon': d_rec['lon'],
                        'Distance': round(dist, 2),
                        'Is_Primary': (j == primary_matches[i])
                    })
            
            compat_clinics = sorted(compat_clinics, key=lambda c: c['Distance'])
            primary = next((c for c in compat_clinics if c['Is_Primary']), compat_clinics[0])
            alternatives = [c for c in compat_clinics if not c['Is_Primary']][:2]
            
            # Primary Route Network Arc (Green)
            network_arcs.append({
                'from_lat': p_rec['lat'], 'from_lon': p_rec['lon'],
                'to_lat': primary['Clinic_Lat'], 'to_lon': primary['Clinic_Lon'],
                'color': [16, 185, 129, 200]
            })

            # Backup Route Network Arcs (Dashed Blue/Gray)
            for alt in alternatives:
                network_arcs.append({
                    'from_lat': p_rec['lat'], 'from_lon': p_rec['lon'],
                    'to_lat': alt['Clinic_Lat'], 'to_lon': alt['Clinic_Lon'],
                    'color': [59, 130, 246, 60]
                })

            patient_profiles.append({
                'Patient_ID': p_rec['Patient_ID'],
                'Insurance': p_rec['Insurance'],
                'lat': p_rec['lat'], 'lon': p_rec['lon'],
                'Primary_Clinic': primary['Clinic_ID'],
                'Primary_Distance': primary['Distance'],
                'Alternatives': alternatives
            })

        st.session_state.patients_df = pd.DataFrame(patient_profiles)
        st.session_state.doctors_df = doctors
        st.session_state.arcs_df = pd.DataFrame(network_arcs)
        st.session_state.data_generated = True

# Dashboard Rendering
if st.session_state.data_generated:
    patients_df = st.session_state.patients_df
    doctors_df = st.session_state.doctors_df
    arcs_df = st.session_state.arcs_df

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Patients Matched", len(patients_df))
    m2.metric("Active Clinics", len(doctors_df))
    m3.metric("Avg Travel Distance", f"{patients_df['Primary_Distance'].mean():.1f} mi")
    m4.metric("Network Status", "Optimal", delta="100% Coverage")

    st.markdown("---")

    col_map, col_inspector = st.columns([1.5, 1])

    with col_map:
        st.subheader("🌐 Network Graph: Patient-to-Clinic Connections")
        
        # 3D Network Layer Setup
        arc_layer = pdk.Layer(
            "ArcLayer",
            data=arcs_df,
            get_source_position=["from_lon", "from_lat"],
            get_target_position=["to_lon", "to_lat"],
            get_color="color",
            get_width=2,
            get_tilt=15,
        )

        patient_layer = pdk.Layer(
            "ScatterplotLayer",
            data=patients_df,
            get_position=["lon", "lat"],
            get_color="[239, 68, 68, 200]", # Red nodes for Patients
            get_radius=300,
            pickable=True,
        )

        clinic_layer = pdk.Layer(
            "ScatterplotLayer",
            data=doctors_df,
            get_position=["lon", "lat"],
            get_color="[16, 185, 129, 250]", # Green nodes for Clinics
            get_radius=600,
            pickable=True,
        )

        view_state = pdk.ViewState(
            latitude=patients_df['lat'].mean(),
            longitude=patients_df['lon'].mean(),
            zoom=10,
            pitch=45
        )

        st.pydeck_chart(pdk.Deck(
            layers=[arc_layer, patient_layer, clinic_layer],
            initial_view_state=view_state,
            tooltip={"text": "Node Details: Lat {lat}, Lon {lon}"}
        ))
        st.caption("🔴 Red = Patients | 🟢 Green = Clinics | 🟩 Solid Arcs = Primary Match | 🟦 Faded Arcs = Backup Options")

    with col_inspector:
        st.subheader("🔍 Patient Profile Inspector")
        selected_id = st.selectbox("Select Patient File:", patients_df['Patient_ID'])
        row = patients_df[patients_df['Patient_ID'] == selected_id].iloc[0]

        st.markdown(f"""
        <div class="card">
            <h4>Patient File: {row['Patient_ID']}</h4>
            <p><strong>Insurance Network:</strong> {row['Insurance']}</p>
            <p><strong>Top Recommended Match:</strong> <span class="badge-primary">{row['Primary_Clinic']}</span></p>
            <p><strong>Estimated Distance:</strong> {row['Primary_Distance']} miles</p>
        </div>
        """, unsafe_allow_html=True)

        st.write("**Alternative Backups:**")
        for idx, alt in enumerate(row['Alternatives']):
            st.write(f"• **Option {idx+2}:** {alt['Clinic_ID']} ({alt['Distance']} miles away)")
