"""
=============================================================================
Disease Prediction System - Streamlit Custom CSS Styling
=============================================================================
Defines clean, modern, and accessible medical dashboard UI styles.
=============================================================================
"""

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    /* Main Container Padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Header Styling */
    .app-header {
        margin-bottom: 1.5rem;
    }
    .app-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.25rem;
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }
    .app-subtitle {
        font-size: 1.05rem;
        color: #475569;
        font-weight: 500;
        margin-bottom: 1rem;
    }

    /* Disclaimer Banner */
    .disclaimer-card {
        background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
        border: 1px solid #fde68a;
        border-left: 5px solid #d97706;
        border-radius: 8px;
        padding: 12px 18px;
        font-size: 0.88rem;
        color: #92400e;
        line-height: 1.45;
        margin-bottom: 1.75rem;
        box-shadow: 0 1px 2px rgba(0,0,0,0.03);
    }

    /* Summary Metric Card */
    .metric-card-container {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.02), 0 1px 2px rgba(0,0,0,0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        margin-bottom: 1rem;
    }
    .metric-card-container:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.06);
    }
    .metric-label {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .metric-subtext {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-top: 4px;
    }

    /* Section Headers */
    .section-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 1.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    }
    .section-title {
        font-size: 1.15rem;
        font-weight: 600;
        color: #1e293b;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #f1f5f9;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* Result Card - Malignant */
    .result-card-malignant {
        background: linear-gradient(135deg, #fff5f5 0%, #fed7d7 100%);
        border: 2px solid #e53e3e;
        border-radius: 12px;
        padding: 24px;
        margin-top: 1.5rem;
        box-shadow: 0 4px 6px rgba(229, 62, 62, 0.1);
    }

    /* Result Card - Benign */
    .result-card-benign {
        background: linear-gradient(135deg, #f0fff4 0%, #c6f6d5 100%);
        border: 2px solid #38a169;
        border-radius: 12px;
        padding: 24px;
        margin-top: 1.5rem;
        box-shadow: 0 4px 6px rgba(56, 161, 105, 0.1);
    }

    /* Badges */
    .badge-primary {
        background-color: #e0f2fe;
        color: #0369a1;
        padding: 3px 10px;
        border-radius: 9999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .badge-success {
        background-color: #dcfce7;
        color: #15803d;
        padding: 3px 10px;
        border-radius: 9999px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    /* Sidebar Version Footer */
    .sidebar-footer {
        padding-top: 1rem;
        border-top: 1px solid #e2e8f0;
        margin-top: 2rem;
        font-size: 0.78rem;
        color: #94a3b8;
        text-align: center;
    }
</style>
"""
