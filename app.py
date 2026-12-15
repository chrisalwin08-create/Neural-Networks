
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(
    page_title="NeuroLab | Neural Network Explorer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background-color: #0B1020;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111A2E;
}

.hero {
    padding: 35px;
    border-radius: 18px;
    background: linear-gradient(
        120deg,
        #17294B,
        #20204A
    );
    border: 1px solid #35466C;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 48px;
    color: #FFFFFF;
}

.hero p {
    font-size: 17px;
    color: #C4D0E8;
}

.metric-card {
    background: #151F35;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #293957;
}

.metric-title {
    color: #A5B4CC;
    font-size: 14px;
}

.metric-value {
    font-size: 28px;
    font-weight: bold;
    color: #FFFFFF;
}

</style>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

st.sidebar.title("🧠 NeuroLab")
st.sidebar.caption("Neural Network Explorer")

st.sidebar.divider()

navigation = [
    "Dashboard",
    "Dataset Explorer",
    "Algorithm Recommendation",
    "Neural Network Builder",
    "Activation Function Lab",
    "Training & Backpropagation",
    "Deep Network Lab",
    "Vanishing Gradient Lab",
    "Hyperparameter Optimization",
    "Regularization Lab",
    "Model Comparison",
    "UNIT V Learning Center"
]

selected = st.sidebar.radio(
    "NAVIGATION",
    navigation
)

st.sidebar.divider()

st.sidebar.success("Phase 1 Development")

st.sidebar.caption(
    "Interactive AI/ML Learning Platform"
)


# ---------------- DASHBOARD ----------------

if selected == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>NeuroLab 🧠</h1>
        <p>
        An Interactive Neural Network Learning
        and Experimentation Platform
        </p>
        <p>
        Understand. Experiment. Train. Discover.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # METRICS

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("INPUT MODES", "03", "Live / Images / Numerical"),
        ("LEARNING MODULES", "12", "UNIT V Concepts"),
        ("ML ENGINES", "02", "NumPy / TensorFlow"),
        ("VERSION", "0.1.0", "Phase 1")
    ]

    for col, item in zip(
        [c1, c2, c3, c4], metrics
    ):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">
                    {item[0]}
                </div>
                <div class="metric-value">
                    {item[1]}
                </div>
                <div class="metric-title">
                    {item[2]}
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")

    st.subheader("Welcome to NeuroLab")

    st.write(
        "Explore neural networks through practical "
        "experiments, mathematical calculations, "
        "interactive visualizations and model analysis."
    )

    # QUICK ACCESS

    st.subheader("Explore Modules")

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.subheader("Dataset Explorer")
            st.write(
                "Upload numerical datasets, "
                "medical images or live sensor data."
            )

        with st.container(border=True):
            st.subheader("Neural Network Builder")
            st.write(
                "Create and configure neural "
                "network architectures."
            )

    with col2:
        with st.container(border=True):
            st.subheader("Algorithm Recommendation")
            st.write(
                "Find suitable algorithms "
                "based on your input data."
            )

        with st.container(border=True):
            st.subheader("Experiment Lab")
            st.write(
                "Train models and analyse "
                "their performance."
            )

    # UNIT V TOPICS

    st.divider()

    st.subheader("UNIT V – Neural Networks")

    topics = [
        "Perceptron",
        "Multilayer Perceptron",
        "Activation Functions",
        "Network Training",
        "Gradient Descent",
        "Stochastic Gradient Descent",
        "Error Backpropagation",
        "Shallow to Deep Networks",
        "Unit Saturation",
        "Vanishing Gradient",
        "ReLU",
        "Hyperparameter Tuning",
        "Batch Normalization",
        "Regularization",
        "Dropout"
    ]

    for i in range(0, len(topics), 3):
        cols = st.columns(3)

        for j, col in enumerate(cols):
            if i + j < len(topics):
                with col:
                    st.markdown(
                        f"**{i+j+1}. {topics[i+j]}**"
                    )

    # SYSTEM ARCHITECTURE

    st.divider()

    st.subheader("NeuroLab Workflow")

    stages = [
        "Input Data",
        "Preprocessing",
        "Model Selection",
        "Neural Network",
        "Results"
    ]

    fig = go.Figure(
        go.Funnel(
            y=stages,
            x=[100, 85, 70, 55, 40],
            textinfo="none"
        )
    )

    fig.update_layout(
        template="plotly_dark",
        height=350,
        paper_bgcolor="#0B1020",
        plot_bgcolor="#0B1020"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        "NeuroLab is an educational platform "
        "for understanding and experimenting "
        "with neural networks."
    )


# ---------------- OTHER PAGES ----------------

else:

    st.title(selected)

    descriptions = {
        "Dataset Explorer":
            "Explore live data, medical images and numerical datasets.",

        "Algorithm Recommendation":
            "Automatically recommend or manually select suitable algorithms.",

        "Neural Network Builder":
            "Build Perceptron, MLP and deep neural network architectures.",

        "Activation Function Lab":
            "Experiment with Sigmoid, Tanh, ReLU and Softmax.",

        "Training & Backpropagation":
            "Explore forward propagation, loss and backward propagation.",

        "Deep Network Lab":
            "Compare shallow and deep neural network architectures.",

        "Vanishing Gradient Lab":
            "Understand gradient saturation and vanishing gradients.",

        "Hyperparameter Optimization":
            "Experiment with learning rate, epochs and batch size.",

        "Regularization Lab":
            "Explore L1, L2, dropout and batch normalization.",

        "Model Comparison":
            "Compare model performance and training results.",

        "UNIT V Learning Center":
            "Learn all UNIT V concepts through theory and experiments."
    }

    st.write(descriptions.get(selected, ""))

    st.warning(
        "This module is scheduled for implementation "
        "in an upcoming development phase."
    )

    st.caption(
        "NeuroLab | Neural Network Explorer"
    )


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "NeuroLab v0.1.0 | UNIT V Neural Networks | "
    "Educational Use Only"
)
