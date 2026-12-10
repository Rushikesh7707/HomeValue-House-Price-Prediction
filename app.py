
import streamlit as st
import pandas as pd
import joblib
import altair as alt

# Store prediction history
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="HomeValue | Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------


model = joblib.load("notebooks/house_price_model.pkl")
model_columns = joblib.load("notebooks/model_columns.pkl")

# ---------------- LOAD DATASET ----------------

df = pd.read_csv("dataset/Indian_House_Price_Dataset.csv")

city_localities = (
    df.groupby("City")["Locality"]
    .unique()
    .apply(list)
    .to_dict()
)

# ---------------- CUSTOM CSS ----------------


st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #f4f7fc;
    color: #1e293b;
    font-family: 'Segoe UI', sans-serif;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #102a43;
}

[data-testid="stSidebar"] * {
    color: #ffffff;
}

/* Sidebar navigation */
[data-testid="stSidebar"] label {
    color: #ffffff !important;
}

/* Headings */
h1, h2, h3 {
    color: #163a5f;
    font-weight: 700;
}

/* Hero section */
.hero {
    background: linear-gradient(120deg, #123b65, #2878bd);
    padding: 32px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 5px 18px rgba(20, 60, 100, 0.12);
}

.hero h2 {
    color: white !important;
    font-size: 30px;
    margin-bottom: 8px;
}

.hero p {
    color: #e6f2ff !important;
    font-size: 16px;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #e2eaf3;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 3px 12px rgba(30, 60, 90, 0.06);
}


/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background-color: #2878bd !important;
    color: #ffffff !important;
    border: 1px solid #163f68 !important;
    border-radius: 8px !important;
    padding: 10px 22px !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

/* Fix Predict House Price form button */
.stFormSubmitButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background-color: #2878bd !important;
    color: white !important;
    border: 1px solid #163f68 !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

.stFormSubmitButton > button p,
div[data-testid="stFormSubmitButton"] > button p {
    color: white !important;
}

.stFormSubmitButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background-color: #163f68 !important;
    color: white !important;
}

.stButton > button *,
.stDownloadButton > button * {
    color: #ffffff !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #163f68 !important;
    color: #ffffff !important;
}

.stButton > button:hover {
    background-color: #163f68;
    color: white;
    border: none;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stDateInput input,
.stSelectbox div[data-baseweb="select"] {
    border-radius: 8px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #e2eaf3;
    border-radius: 10px;
    overflow: hidden;
}

/* Dividers */
hr {
    border-color: #dce6f1;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748b;
    padding: 20px;
    margin-top: 35px;
    font-size: 14px;
}


/* Make input fields and dropdowns darker */
.stSelectbox div[data-baseweb="select"] {
    background-color: #263445 !important;
    color: white !important;
}

.stSelectbox div[data-baseweb="select"] * {
    color: white !important;
}

.stNumberInput input {
    background-color: #263445 !important;
    color: white !important;
}

.stTextInput input {
    background-color: #263445 !important;
    color: white !important;
}

/* Dropdown options */
div[role="listbox"] {
    background-color: #263445 !important;
}

div[role="option"] {
    background-color: #263445 !important;
    color: white !important;
}

div[role="option"]:hover {
    background-color: #40536b !important;
}

/* Labels */
.stSelectbox label,
.stNumberInput label,
.stTextInput label,
.stSlider label {
    color: #1f2937 !important;
    font-weight: 600 !important;
}


/* Dataset at a Glance and Technologies Used cards */
.info-card,
.tech-card,
[data-testid="stMetric"] {
    background: #dce8f5 !important;
    border: 1px solid #8ba9c9 !important;
    border-radius: 12px !important;
    padding: 20px !important;
    box-shadow: 0 3px 10px rgba(16, 42, 67, 0.12) !important;
}

/* Make text inside information cards darker */
.info-card *,
.tech-card * {
    color: #102a43 !important;
    font-weight: 600;
}

/* Metric values and labels */
[data-testid="stMetric"] label,
[data-testid="stMetric"] [data-testid="stMetricValue"],
[data-testid="stMetric"] [data-testid="stMetricDelta"] {
    color: #102a43 !important;
}

/* Improve general information box contrast */
div[data-testid="stAlert"] {
    border: 1px solid #8ba9c9;
}


</style>
""", unsafe_allow_html=True)



# ---------------- SIDEBAR ----------------


with st.sidebar:

    st.markdown(
        """
        <div style="text-align:center; padding:10px 0 20px 0;">
            <h2 style="color:white; margin-bottom:0;">
                🏠 HomeValue
            </h2>
            <p style="color:#cbdcf0; font-size:13px;">
                Indian Real Estate Analytics
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown(
        "<p style='color:#93c5fd; font-weight:600;'>MAIN MENU</p>",
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Price Prediction",
            "Dataset Insights",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown(
        """
        <div style="
            background:#1b3b59;
            padding:15px;
            border-radius:10px;
            margin-top:15px;
        ">
            <p style="color:white; font-weight:600;">
                📊 Project Information
            </p>
            <p style="color:#cbdcf0; font-size:12px;">
                House Price Prediction using Machine Learning.
            </p>
            <p style="color:#cbdcf0; font-size:12px;">
                Dataset: 5,000 property records
            </p>
            <p style="color:#cbdcf0; font-size:12px;">
                Technology: Python, Pandas, Streamlit
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )





# ---------------- HOME PAGE ----------------

# ---------------- DASHBOARD PAGE ----------------

if page == "Dashboard":

    
    st.markdown(
    '<div class="hero">'
    '<p style="font-size:13px; letter-spacing:2px; '
    'text-transform:uppercase;">INDIAN REAL ESTATE ANALYTICS</p>'
    '<h2>Welcome to HomeValue 🏠</h2>'
    '<p>Explore property market insights and predict '
    'house prices across Indian cities.</p>'
    '</div>',
    unsafe_allow_html=True
)


    st.subheader("📊 Real Estate Dashboard")
    st.caption("A quick overview of the Indian housing market.")

    

    # Dashboard Statistics

    total_properties = len(df)
    average_price = df["Price"].mean()
    total_cities = df["City"].nunique()
    total_property_types = df["Property_Type"].nunique()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("🏘️ Total Properties", f"{total_properties:,}")
    col2.metric("💰 Average Property Price", f"₹{average_price / 100000:.2f} L")
    col3.metric("🏙️ Cities Covered", total_cities)
    col4.metric("🏠 Property Types", total_property_types)

    st.info(
        "All dashboard statistics are generated using "
        "the Indian House Price dataset."
    )
    # ---------------- CITY-WISE PRICE ANALYSIS ----------------

    st.divider()

    st.subheader("🏙️ City-wise Property Price Analysis")

    st.write(
        "Compare the average property prices across different cities."
    )

    city_data = (
        df.groupby("City")["Price"]
        .mean()
        .reset_index()
    )

    city_data["Average Price (Lakhs)"] = (
        city_data["Price"] / 100000
    )

    city_chart = alt.Chart(city_data).mark_bar(
        color="#2878bd"
    ).encode(
        x=alt.X(
            "City:N",
            sort="-y",
            title="City"
        ),
        y=alt.Y(
            "Average Price (Lakhs):Q",
            title="Average Price (₹ Lakhs)"
        ),
        tooltip=[
            alt.Tooltip("City:N", title="City"),
            alt.Tooltip(
                "Average Price (Lakhs):Q",
                title="Average Price",
                format=".2f"
            )
        ]
    ).properties(
        height=350
    )

    st.altair_chart(
        city_chart,
        use_container_width=True,
        theme=None
    )
        # ---------------- PROPERTY TYPE DISTRIBUTION ----------------

    st.divider()

    st.subheader("📊 Property Market Analysis")

    st.write("Explore property distribution and average prices by BHK.")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        st.subheader("🏠 Property Type Distribution")

        property_data = (
            df["Property_Type"]
            .value_counts()
            .reset_index()
        )

        property_data.columns = ["Property Type", "Count"]

        property_chart = alt.Chart(property_data).mark_arc(
            innerRadius=60
        ).encode(
            theta=alt.Theta("Count:Q"),
            color=alt.Color("Property Type:N"),
            tooltip=[
                alt.Tooltip("Property Type:N"),
                alt.Tooltip("Count:Q")
            ]
        ).properties(
            height=350
        )

        st.altair_chart(
            property_chart,
            use_container_width=True,
            theme=None
        )

    with chart_col2:

        st.subheader("🛏️ Average Price by BHK")

        bhk_data = (
            df.groupby("BHK")["Price"]
            .mean()
            .reset_index()
        )

        bhk_data["Average Price (Lakhs)"] = (
            bhk_data["Price"] / 100000
        )

        bhk_chart = alt.Chart(bhk_data).mark_bar(
            color="#2878bd"
        ).encode(
            x=alt.X(
                "BHK:O",
                title="Number of BHK"
            ),
            y=alt.Y(
                "Average Price (Lakhs):Q",
                title="Average Price (₹ Lakhs)"
            ),
            tooltip=[
                alt.Tooltip("BHK:O", title="BHK"),
                alt.Tooltip(
                    "Average Price (Lakhs):Q",
                    title="Average Price",
                    format=".2f"
                )
            ]
        ).properties(
            height=350
        )

        st.altair_chart(
            bhk_chart,
            use_container_width=True,
            theme=None
        )
        

elif page == "Price Prediction":

    
    st.markdown(
        '<div class="hero">'
        '<p style="font-size:13px; letter-spacing:2px;">'
        'PROPERTY PRICE ESTIMATOR</p>'
        '<h2>Find Your Property Value 🏡</h2>'
        '<p>Get an estimated property price using '
        'Machine Learning and Indian real estate data.</p>'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div style="
            background: white;
            padding: 22px;
            border-radius: 14px;
            border: 1px solid #e2eaf3;
            margin-bottom: 20px;
        ">
            <h3 style="color:#163a5f; margin:0;">
                🏢 Property Information
            </h3>
            <p style="color:#64748b; margin-bottom:0;">
                Enter the location and property details
                to calculate an estimated market value.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


    # City and Locality Dropdowns
    location_col1, location_col2 = st.columns(2)

    with location_col1:
        city = st.selectbox(
            "Select City",
            list(city_localities.keys())
        )

    with location_col2:
        locality = st.selectbox(
            "Select Locality",
            city_localities[city]
        )

    # ---------------- PROPERTY FORM ----------------

    with st.form("property_form"):

        col1, col2 = st.columns(2)

        with col1:
            property_type = st.selectbox(
                "Property Type",
                ["Apartment", "Villa", "Independent House",
                 "Penthouse", "Builder Floor"]
            )

            furnishing = st.selectbox(
                "Furnishing Status",
                ["Unfurnished", "Furnished", "Semi-Furnished"]
            )

            bhk = st.selectbox(
                "Number of BHK",
                [1, 2, 3, 4, 5]
            )

            size = st.number_input(
                "Property Size (sqft)",
                min_value=450,
                max_value=3500,
                value=1500
            )

            year_built = st.number_input(
                "Year Built",
                min_value=1998,
                max_value=2026,
                value=2020
            )

        with col2:
            parking = st.selectbox(
                "Parking",
                [0, 1, 2, 3, 4]
            )

            metro_distance = st.number_input(
                "Metro Distance (km)",
                min_value=0.2,
                max_value=20.0,
                value=2.5
            )

            school_distance = st.number_input(
                "School Distance (km)",
                min_value=0.2,
                max_value=15.0,
                value=1.5
            )

            hospital_distance = st.number_input(
                "Hospital Distance (km)",
                min_value=0.2,
                max_value=15.0,
                value=2.0
            )

            location_rating = st.slider(
                "Location Rating",
                min_value=3,
                max_value=10,
                value=8
            )

            amenities_score = st.slider(
                "Amenities Score",
                min_value=1,
                max_value=5,
                value=4
            )

        property_age = 2026 - year_built

        st.divider()

        submit = st.form_submit_button(
            "🔍 Predict House Price"
        )


    # ---------------- PREDICTION ----------------

    if submit:

        property_details = {
            "BHK": bhk,
            "Size_sqft": size,
            "Year_Built": year_built,
            "Property_Age": property_age,
            "Parking": parking,
            "Metro_Distance_km": metro_distance,
            "School_Distance_km": school_distance,
            "Hospital_Distance_km": hospital_distance,
            "Location_Rating": location_rating,
            "Amenities_Score": amenities_score,
            "City": city,
            "Locality": locality,
            "Property_Type": property_type,
            "Furnishing_Status": furnishing
        }

        new_property = pd.DataFrame([property_details])

        new_property = pd.get_dummies(
            new_property,
            columns=[
                "City",
                "Locality",
                "Property_Type",
                "Furnishing_Status"
            ],
            dtype=int
        )

        new_property = new_property.reindex(
            columns=model_columns,
            fill_value=0
        )

        predicted_price = model.predict(new_property)[0]

        # Save prediction history
        st.session_state.prediction_history.append({
            "City": city,
            "Locality": locality,
            "BHK": bhk,
            "Property Type": property_type,
            "Predicted Price (Lakhs)": round(predicted_price / 100000, 2)
        })


        # ---------------- RESULT CARD ----------------

        st.divider()
        st.subheader("📊 Prediction Result")

        st.success("House price predicted successfully!")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
           
          
            st.markdown(
                f"""
                <div style="
                    background: linear-gradient(135deg, #163a5f, #2878bd);
                    padding: 25px;
                    border-radius: 14px;
                    color: white;
                    min-height: 125px;
                ">
                    <p style="margin:0; color:#e6f2ff;">
                        ESTIMATED PROPERTY PRICE
                    </p>
                    <h2 style="color:white; margin-top:12px;">
                        ₹ {predicted_price / 100000:.2f} Lakhs
                    </h2>
                </div>
                """,
                unsafe_allow_html=True
            )

        with result_col2:
            st.markdown(
                f"""
                <div style="
                    background: white;
                    padding: 25px;
                    border: 1px solid #e2eaf3;
                    border-radius: 14px;
                    min-height: 125px;
                ">
                    <p style="color:#64748b; margin:0;">
                        PROPERTY SIZE
                    </p>
                    <h2 style="color:#163a5f; margin-top:12px;">
                        {size:,} sqft
                    </h2>
                </div>
                """,
                unsafe_allow_html=True
            )

        # ---------------- PROPERTY SUMMARY ----------------
        report = pd.DataFrame([{
            "City": city,
            "Locality": locality,
            "BHK": bhk,
            "Property Type": property_type,
            "Property Size": size,
            "Furnishing": furnishing,
            "Predicted Price (Lakhs)": round(predicted_price / 100000, 2)
        }])

        st.download_button(
            "📥 Download Prediction Report",
            data=report.to_csv(index=False),
            file_name="HomeValue_Prediction_Report.csv",
            mime="text/csv"
        )
        st.subheader("🏠 Property Summary")

        details_col1, details_col2, details_col3 = st.columns(3)

        with details_col1:
            st.write("**City**")
            st.write(city)

            st.write("**Locality**")
            st.write(locality)

            st.write("**BHK**")
            st.write(bhk)

            st.write("**Property Type**")
            st.write(property_type)

        with details_col2:
            st.write("**Furnishing**")
            st.write(furnishing)

            st.write("**Year Built**")
            st.write(year_built)

            st.write("**Property Age**")
            st.write(f"{property_age} years")

            st.write("**Parking**")
            st.write(parking)

        with details_col3:
            st.write("**Metro Distance**")
            st.write(f"{metro_distance} km")

            st.write("**School Distance**")
            st.write(f"{school_distance} km")

            st.write("**Hospital Distance**")
            st.write(f"{hospital_distance} km")

            st.write("**Location Rating**")
            st.write(f"{location_rating}/10")

       
        # ---------------- PRICE COMPARISON ----------------

        st.divider()
        st.subheader("📈 Price Comparison")

        comparison = pd.DataFrame({
            "Property": [
                "Predicted Price",
                "Dataset Average"
            ],
            "Price (Lakhs)": [
                predicted_price / 100000,
                255.27
            ]
        })

        chart = alt.Chart(comparison).mark_bar(
            color="#2878bd",
            cornerRadiusTopLeft=6,
            cornerRadiusTopRight=6
        ).encode(
            x=alt.X(
                "Property:N",
                title="",
                sort=None,
                axis=alt.Axis(
                    labelAngle=0,
                    labelColor="#334155",
                    labelFontSize=13
                )
            ),
            y=alt.Y(
                "Price (Lakhs):Q",
                title="Price (Lakhs)",
                axis=alt.Axis(
                    labelColor="#334155",
                    titleColor="#15365c"
                )
            ),
            tooltip=[
                alt.Tooltip("Property:N"),
                alt.Tooltip("Price (Lakhs):Q", format=".2f")
            ]
        ).properties(
            height=350,
            background="#ffffff"
        ).configure_view(
            strokeOpacity=0
        ).configure_axis(
            gridColor="#e2e8f0"
        )

        st.altair_chart(
            chart,
            use_container_width=True
        )

        st.caption(
            "Dataset average is a general reference across all "
            "properties in the dataset."
        )
        average_price = df["Price"].mean()

        if predicted_price > average_price:
            st.info("This property is priced above the dataset average.")
        elif predicted_price < average_price:
            st.info("This property is priced below the dataset average.")
        else:
            st.info("This property is close to the dataset average.")

        st.info(
            "This price is an estimate generated by a Machine "
            "Learning model. Actual market prices may differ."
        )

    else:
        st.info(
            "Fill in the property details and click "
            "'Predict House Price' to view the result."
        )


    # Prediction History
    st.divider()
    st.subheader("📜 Prediction History")

    if st.session_state.prediction_history:

        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No prediction history available yet.")

# ---------------- DATASET INSIGHTS PAGE ----------------

elif page == "Dataset Insights":

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Properties", len(df))

    col2.metric(
        "Average Price",
        f"₹ {df['Price'].mean()/100000:.2f} Lakhs"
    )

    col3.metric(
        "Highest Price",
        f"₹ {df['Price'].max()/100000:.2f} Lakhs"
    )

    st.markdown(
        '<div class="hero">'
        '<p style="font-size:13px; letter-spacing:2px;">'
        'DATA EXPLORATION</p>'
        '<h2>Indian Real Estate Dataset 📊</h2>'
        '<p>Explore property records, city-wise prices and '
        'important information about the housing dataset.</p>'
        '</div>',
        unsafe_allow_html=True
    )


    st.subheader("📈 Dataset at a Glance")
    st.caption("A summary of the property dataset used in this project.")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Total Cities", df["City"].nunique())
    col3.metric("Average Price", f"₹{df['Price'].mean()/100000:.2f} L")

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.divider()

    st.subheader("Average Property Price by City")

    city_insights = (
        df.groupby("City")["Price"]
        .mean()
        .reset_index()
    )

    city_insights["Average Price (Lakhs)"] = (
        city_insights["Price"] / 100000
    )

    insights_chart = alt.Chart(city_insights).mark_bar(
        color="#2878bd"
    ).encode(
        x=alt.X("City:N", title="City"),
        y=alt.Y(
            "Average Price (Lakhs):Q",
            title="Average Price (₹ Lakhs)"
        ),
        tooltip=["City", "Average Price (Lakhs)"]
    ).properties(
        height=350
    )

    st.altair_chart(
        insights_chart,
        use_container_width=True,
        theme=None
    )    

    st.subheader("Property Distribution by City")

    city_count = df["City"].value_counts().reset_index()

    city_count.columns = ["City", "Number of Properties"]

    distribution_chart = alt.Chart(city_count).mark_bar(
        color="#35a17c"
    ).encode(
        x=alt.X("City:N", title="City"),
        y=alt.Y(
            "Number of Properties:Q",
            title="Number of Properties"
        ),
        tooltip=["City", "Number of Properties"]
    ).properties(
        height=350
    )

    st.altair_chart(
        distribution_chart,
        use_container_width=True,
        theme=None
    )

    st.subheader("Property Distribution by Type")

    property_type_count = (
        df["Property_Type"]
        .value_counts()
        .reset_index()
    )

    property_type_count.columns = [
        "Property Type",
        "Number of Properties"
    ]

    type_chart = alt.Chart(property_type_count).mark_bar(
        color="#e69a36"
    ).encode(
        x=alt.X("Property Type:N", title="Property Type"),
        y=alt.Y(
            "Number of Properties:Q",
            title="Number of Properties"
        ),
        tooltip=["Property Type", "Number of Properties"]
    ).properties(
        height=350
    )

    st.altair_chart(
        type_chart,
        use_container_width=True,
        theme=None
    )
    st.subheader("BHK Distribution")

    bhk_count = (
        df["BHK"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    bhk_count.columns = [
        "BHK",
        "Number of Properties"
    ]

    bhk_chart = alt.Chart(bhk_count).mark_bar(
        color="#8e65b5"
    ).encode(
        x=alt.X("BHK:O", title="Number of BHK"),
        y=alt.Y(
            "Number of Properties:Q",
            title="Number of Properties"
        ),
        tooltip=["BHK", "Number of Properties"]
    ).properties(
        height=350
    )

    st.altair_chart(
        bhk_chart,
        use_container_width=True,
        theme=None
    )

    st.subheader("Furnishing Status Distribution")

    furnishing_count = (
        df["Furnishing_Status"]
        .value_counts()
        .reset_index()
    )

    furnishing_count.columns = [
        "Furnishing Status",
        "Number of Properties"
    ]

    furnishing_chart = alt.Chart(furnishing_count).mark_bar(
        color="#d47a8c"
    ).encode(
        x=alt.X(
            "Furnishing Status:N",
            title="Furnishing Status"
        ),
        y=alt.Y(
            "Number of Properties:Q",
            title="Number of Properties"
        ),
        tooltip=[
            "Furnishing Status",
            "Number of Properties"
        ]
    ).properties(
        height=350
    )

    st.altair_chart(
        furnishing_chart,
        use_container_width=True,
        theme=None
    )

    st.subheader("Average Property Price by BHK")

    bhk_price = (
        df.groupby("BHK")["Price"]
        .mean()
        .reset_index()
    )

    bhk_price["Average Price (Lakhs)"] = (
        bhk_price["Price"] / 100000
    )

    bhk_price_chart = alt.Chart(bhk_price).mark_bar(
        color="#2878bd"
    ).encode(
        x=alt.X("BHK:O", title="Number of BHK"),
        y=alt.Y(
            "Average Price (Lakhs):Q",
            title="Average Property Price (₹ Lakhs)"
        ),
        tooltip=[
            "BHK",
            "Average Price (Lakhs)"
        ]
    ).properties(
        height=350
    )

    st.altair_chart(
        bhk_price_chart,
        use_container_width=True,
        theme=None
    )


    st.subheader("Average Property Price by Property Type")

    property_price = (
        df.groupby("Property_Type")["Price"]
        .mean()
        .reset_index()
    )

    property_price["Average Price (Lakhs)"] = (
        property_price["Price"] / 100000
    )

    property_price_chart = alt.Chart(property_price).mark_bar(
        color="#35a17c"
    ).encode(
        x=alt.X("Property_Type:N", title="Property Type"),
        y=alt.Y(
            "Average Price (Lakhs):Q",
            title="Average Property Price (₹ Lakhs)"
        ),
        tooltip=[
            "Property_Type",
            "Average Price (Lakhs)"
        ]
    ).properties(
        height=350
    )

    st.altair_chart(
        property_price_chart,
        use_container_width=True,
        theme=None
    )

    st.subheader("Average Price by Furnishing Status")

    furnishing_price = df.groupby("Furnishing_Status")["Price"].mean().reset_index()

    furnishing_price["Average Price (Lakhs)"] = furnishing_price["Price"] / 100000

    chart = alt.Chart(furnishing_price).mark_bar(
        color="#8e65b5"
    ).encode(
        x="Furnishing_Status:N",
        y="Average Price (Lakhs):Q",
        tooltip=["Furnishing_Status", "Average Price (Lakhs)"]
    )

    st.altair_chart(chart, use_container_width=True)
# ---------------- ABOUT PAGE ----------------


elif page == "About Project":

    st.markdown(
        '<div class="hero">'
        '<p style="font-size:13px; letter-spacing:2px;">'
        'PROJECT INFORMATION</p>'
        '<h2>About HomeValue 🏠</h2>'
        '<p>A Machine Learning application for estimating '
        'Indian residential property prices.</p>'
        '</div>',
        unsafe_allow_html=True
    )

    st.subheader("📌 Project Overview")

    st.markdown(
        """
        <div style="
            background:white;
            padding:22px;
            border-radius:14px;
            border:1px solid #e2eaf3;
            line-height:1.8;
        ">
            HomeValue is an Indian Real Estate Analytics and House
            Price Prediction application. It uses a Machine Learning
            model trained on Indian property data to estimate residential
            property prices based on location, property size, BHK,
            furnishing status and nearby facilities.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.info(
        "The application uses Linear Regression for predicting "
        "property prices. The prediction is an estimate and may "
        "differ from actual market prices."
    )

    st.divider()

    st.subheader("✨ Key Features")

    feature_col1, feature_col2 = st.columns(2)

    with feature_col1:
        st.markdown(
            """
            <div style="
                background:white;
                padding:20px;
                border-radius:12px;
                border:1px solid #e2eaf3;
                min-height:190px;
            ">
                <h3>🏙️ Property Details</h3>
                <p>• Multiple Indian cities</p>
                <p>• Different property types</p>
                <p>• Property size and BHK</p>
                <p>• Parking information</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with feature_col2:
        st.markdown(
            """
            <div style="
                background:white;
                padding:20px;
                border-radius:12px;
                border:1px solid #e2eaf3;
                min-height:190px;
            ">
                <h3>📊 Analytics</h3>
                <p>• Locality information</p>
                <p>• Nearby facility distances</p>
                <p>• Location and amenities ratings</p>
                <p>• Machine Learning predictions</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    st.subheader("🛠️ Technologies Used")

    tech1, tech2, tech3, tech4 = st.columns(4)

    tech1.metric("Language", "Python")
    tech2.metric("Data Handling", "Pandas")
    tech3.metric("ML Library", "Scikit-learn")
    tech4.metric("Frontend", "Streamlit")

    st.divider()

    st.subheader("🤖 Machine Learning Models")

    model_col1, model_col2 = st.columns(2)

    with model_col1:
        st.markdown(
            """
            <div style="
                background:white;
                padding:20px;
                border-radius:12px;
                border:1px solid #e2eaf3;
            ">
                <h3>Linear Regression</h3>
                <p>Used to estimate property prices based on
                the selected property features.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with model_col2:
        st.markdown(
            """
            <div style="
                background:white;
                padding:20px;
                border-radius:12px;
                border:1px solid #e2eaf3;
            ">
                <h3>Random Forest</h3>
                <p>Evaluated as another model for comparing
                prediction performance.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.caption(
        "Linear Regression was selected based on the "
        "evaluation results obtained during model testing."
    )


# ---------------- FOOTER ----------------

st.markdown(
    '<div class="footer">'
    'HomeValue | House Price Prediction using Machine Learning'
    '</div>',
    unsafe_allow_html=True
)
