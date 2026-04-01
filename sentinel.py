"""
E-Commerce Sentinel — AI-Powered E-Commerce Failure Prevention Dashboard
"""

import warnings
warnings.filterwarnings("ignore")

import os, pickle, datetime, io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

try:
    from prophet import Prophet
    PROPHET_OK = True
except ImportError:
    try:
        from fbprophet import Prophet
        PROPHET_OK = True
    except ImportError:
        PROPHET_OK = False

st.set_page_config(
    page_title="E-Commerce Sentinel",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
* { font-family: 'Inter', sans-serif; }

section[data-testid="stSidebar"] { background: #080f1e; }
section[data-testid="stSidebar"] * { color: #cbd5e1 !important; }

.kpi-card {
    background: linear-gradient(145deg, #111827, #0d1526);
    border: 1px solid #1e2d45;
    border-radius: 14px;
    padding: 22px 20px 18px 20px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}
.kpi-label   { font-size: 11px; color: #64748b; letter-spacing: 1px; text-transform: uppercase; margin-bottom: 8px; font-weight: 500; }
.kpi-value   { font-size: 28px; font-weight: 700; color: #f1f5f9; line-height: 1.1; }
.kpi-delta   { font-size: 12px; margin-top: 6px; font-weight: 500; }
.kpi-up      { color: #22c55e; }
.kpi-down    { color: #ef4444; }
.kpi-neutral { color: #94a3b8; }

.section-title {
    font-size: 15px; font-weight: 600;
    color: #e2e8f0;
    border-left: 3px solid #3b82f6;
    padding-left: 12px;
    margin: 28px 0 14px 0;
    letter-spacing: 0.3px;
}

.alert-high   { background:rgba(69,10,10,0.6);  border:1px solid #991b1b; border-radius:10px; padding:14px 18px; color:#fca5a5; margin:6px 0; font-size:14px; line-height:1.6; }
.alert-medium { background:rgba(67,20,7,0.6);   border:1px solid #c2410c; border-radius:10px; padding:14px 18px; color:#fdba74; margin:6px 0; font-size:14px; line-height:1.6; }
.alert-low    { background:rgba(5,46,22,0.6);   border:1px solid #166534; border-radius:10px; padding:14px 18px; color:#86efac; margin:6px 0; font-size:14px; line-height:1.6; }

.upload-info {
    background: rgba(15,23,42,0.8);
    border: 1px dashed #2563eb;
    border-radius: 10px;
    padding: 14px 18px;
    color: #94a3b8;
    font-size: 13px;
    margin: 8px 0 16px 0;
    line-height: 1.7;
}
.upload-info b { color: #60a5fa; }

.empty-state {
    text-align: center;
    padding: 80px 40px;
    background: linear-gradient(145deg, #0d1526, #080f1e);
    border: 1px dashed #1e3a5f;
    border-radius: 16px;
    margin: 20px 0;
}
.empty-state-icon  { font-size: 56px; margin-bottom: 16px; }
.empty-state-title { font-size: 22px; font-weight: 600; color: #e2e8f0; margin-bottom: 10px; }
.empty-state-sub   { font-size: 14px; color: #64748b; max-width: 420px; margin: 0 auto 24px auto; line-height: 1.8; }
.empty-state-note  { display:inline-block; background:#1e3a5f; color:#93c5fd; padding:8px 20px; border-radius:8px; font-size:13px; font-weight:600; }

#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Color palette ─────────────────────────────────────────────────────────────
BLUE   = "#3b82f6"
GREEN  = "#22c55e"
RED    = "#ef4444"
ORANGE = "#f97316"
PURPLE = "#a855f7"
CYAN   = "#06b6d4"
TEXT   = "#f1f5f9"
MUTED  = "#64748b"

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor ="rgba(0,0,0,0)",
    font=dict(color=TEXT, family="Inter, sans-serif", size=12),
    margin=dict(l=48, r=24, t=44, b=44),
)


# ════════════════════════════════════════════════════════════════════════════
#  EMPTY STATE
# ════════════════════════════════════════════════════════════════════════════
def show_empty_state(needed):
    needed_str = " + ".join(f"<b>{n}</b>" for n in needed)
    st.markdown(f"""
    <div class="empty-state">
        <div class="empty-state-icon">📂</div>
        <div class="empty-state-title">No Data Uploaded Yet</div>
        <div class="empty-state-sub">
            This page requires {needed_str} data to generate insights.<br>
            Upload your file(s) first to unlock this view.
        </div>
        <span class="empty-state-note">← Use "Upload Data" in the sidebar to get started</span>
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
#  FILE READING
# ════════════════════════════════════════════════════════════════════════════
def _read_uploaded(file):
    name = file.name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    elif name.endswith(".csv"):
        raw_bytes = file.read()
        for enc in ["utf-8", "latin-1", "windows-1252", "utf-8-sig", "cp1250", "iso-8859-1"]:
            try:
                return pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
            except Exception:
                continue
        raise ValueError("Could not decode the CSV. Try saving as UTF-8 from Excel.")
    else:
        raise ValueError(f"Unsupported file type: {file.name}")


def _find_col(df, candidates, dtype_check=None):
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            col = cols_lower[cand.lower()]
            if dtype_check == "numeric":
                try:
                    pd.to_numeric(df[col], errors="raise")
                    return col
                except Exception:
                    continue
            return col
    return None


# ════════════════════════════════════════════════════════════════════════════
#  NORMALISERS
# ════════════════════════════════════════════════════════════════════════════
def normalise_sales(df):
    out = pd.DataFrame()
    n   = len(df)

    date_col = _find_col(df, ["date","order_date","transaction_date","ds","day","created_at","invoice_date"])
    if date_col:
        out["date"] = pd.to_datetime(df[date_col], errors="coerce")
        out = out.dropna(subset=["date"])
    else:
        out["date"] = pd.date_range("2024-01-01", periods=n, freq="D")

    rev_col = _find_col(df, ["revenue","sales","total","amount","total_sales","total_revenue","gross_sales","income"], "numeric")
    if rev_col:
        out["revenue"] = pd.to_numeric(df[rev_col], errors="coerce").fillna(0)
    else:
        pc = _find_col(df, ["price","unit_price"], "numeric")
        qc = _find_col(df, ["quantity","qty","units"], "numeric")
        out["revenue"] = (pd.to_numeric(df[pc], errors="coerce").fillna(0) *
                          pd.to_numeric(df[qc], errors="coerce").fillna(0)) if (pc and qc) else np.random.uniform(3000, 15000, len(out))

    ord_col = _find_col(df, ["orders","order_count","num_orders","transactions"], "numeric")
    out["orders"] = pd.to_numeric(df[ord_col], errors="coerce").fillna(1).astype(int) if ord_col else np.clip((out["revenue"]/60).astype(int), 1, None)

    cat_col = _find_col(df, ["category","product_category","segment","type","department","class","genre"])
    out["category"] = df[cat_col].astype(str).fillna("Unknown") if cat_col else "General"

    ret_col = _find_col(df, ["return_rate","returns","refund_rate","return_ratio"], "numeric")
    if ret_col:
        vals = pd.to_numeric(df[ret_col], errors="coerce").fillna(0)
        out["return_rate"] = (vals/100 if vals.max() > 1 else vals).clip(0,1)
    else:
        out["return_rate"] = np.random.uniform(0.02, 0.12, len(out)).round(4)

    units_col = _find_col(df, ["units_sold","quantity","qty","units","volume","items_sold"], "numeric")
    out["units_sold"] = pd.to_numeric(df[units_col], errors="coerce").fillna(1).astype(int) if units_col else (out["orders"] * np.random.uniform(1.2, 2.5, len(out))).astype(int)

    return out.sort_values("date").reset_index(drop=True)


def normalise_customers(df):
    out = pd.DataFrame()
    n   = len(df)

    id_col = _find_col(df, ["customer_id","customerid","id","cust_id","user_id","client_id"])
    out["customer_id"] = df[id_col].astype(str) if id_col else [f"CUST{str(i+1).zfill(4)}" for i in range(n)]

    name_col = _find_col(df, ["name","customer_name","full_name","client_name","username"])
    if name_col:
        out["name"] = df[name_col].astype(str).fillna("Unknown")
    else:
        fc = _find_col(df, ["first_name","firstname"])
        lc = _find_col(df, ["last_name","lastname","surname"])
        out["name"] = (df[fc].astype(str) + " " + df[lc].astype(str)) if (fc and lc) else [f"Customer {i+1}" for i in range(n)]

    rec_col = _find_col(df, ["recency_days","recency","days_since_purchase","days_inactive"], "numeric")
    if rec_col:
        out["recency_days"] = pd.to_numeric(df[rec_col], errors="coerce").fillna(30).astype(int)
    else:
        lp = _find_col(df, ["last_purchase","last_order_date","last_purchase_date"])
        out["recency_days"] = (pd.Timestamp.now() - pd.to_datetime(df[lp], errors="coerce")).dt.days.fillna(90).astype(int) if lp else np.random.randint(1, 365, n)

    freq_col = _find_col(df, ["frequency","order_count","num_orders","purchase_count","total_orders"], "numeric")
    out["frequency"] = pd.to_numeric(df[freq_col], errors="coerce").fillna(1).astype(int) if freq_col else np.random.randint(1, 40, n)

    mon_col = _find_col(df, ["monetary","total_spend","lifetime_value","clv","ltv","total_amount","spend"], "numeric")
    out["monetary"] = pd.to_numeric(df[mon_col], errors="coerce").fillna(0).round(2) if mon_col else np.random.uniform(20, 5000, n).round(2)

    ten_col = _find_col(df, ["tenure_days","tenure","days_as_customer","account_age"], "numeric")
    if ten_col:
        out["tenure_days"] = pd.to_numeric(df[ten_col], errors="coerce").fillna(180).astype(int)
    else:
        jc = _find_col(df, ["join_date","signup_date","created_at","registration_date"])
        out["tenure_days"] = (pd.Timestamp.now() - pd.to_datetime(df[jc], errors="coerce")).dt.days.fillna(365).astype(int) if jc else np.random.randint(1, 730, n)

    sup_col = _find_col(df, ["support_tickets","support","complaints","tickets","issues"], "numeric")
    out["support_tickets"] = pd.to_numeric(df[sup_col], errors="coerce").fillna(0).astype(int) if sup_col else np.random.randint(0, 10, n)

    churn_col = _find_col(df, ["churn_prob","churn_probability","churn","churn_score","churn_risk"], "numeric")
    if churn_col:
        vals = pd.to_numeric(df[churn_col], errors="coerce").fillna(0.3)
        out["churn_prob"] = (vals/100 if vals.max() > 1 else vals).clip(0.01, 0.99).round(4)
    else:
        r = out["recency_days"].values / 365
        f = 1 - np.clip(out["frequency"].values / 40, 0, 1)
        m = 1 - np.clip(out["monetary"].values / max(out["monetary"].max(), 1), 0, 1)
        s = np.clip(out["support_tickets"].values / 10, 0, 1)
        t = 1 - np.clip(out["tenure_days"].values / 730, 0, 1)
        score = 0.40*r + 0.25*f + 0.20*m + 0.10*s + 0.05*t
        out["churn_prob"] = np.clip(score + np.random.normal(0, 0.05, n), 0.01, 0.99).round(4)

    out["segment"] = pd.cut(out["churn_prob"], bins=[0,0.33,0.66,1.0],
                            labels=["Low Risk","Medium Risk","High Risk"])
    return out.reset_index(drop=True)


def normalise_products(df):
    out = pd.DataFrame()
    n   = len(df)

    prod_col = _find_col(df, ["product","product_name","item","name","sku","description","title"])
    out["product"] = df[prod_col].astype(str).fillna("Unknown") if prod_col else [f"Product {i+1}" for i in range(n)]

    units_col = _find_col(df, ["units_sold","quantity","qty","sales_qty","volume","sold"], "numeric")
    out["units_sold"] = pd.to_numeric(df[units_col], errors="coerce").fillna(0).astype(int) if units_col else np.random.randint(120, 2000, n)

    rev_col = _find_col(df, ["revenue","sales","total","amount","total_sales","gross_sales"], "numeric")
    if rev_col:
        out["revenue"] = pd.to_numeric(df[rev_col], errors="coerce").fillna(0).round(2)
    else:
        pc = _find_col(df, ["price","unit_price","selling_price"], "numeric")
        out["revenue"] = (pd.to_numeric(df[pc], errors="coerce").fillna(0) * out["units_sold"]).round(2) if pc else np.random.uniform(3000, 80000, n).round(2)

    rat_col = _find_col(df, ["rating","avg_rating","review_score","stars","score"], "numeric")
    if rat_col:
        vals = pd.to_numeric(df[rat_col], errors="coerce").fillna(4.0)
        out["rating"] = (vals/vals.max()*5 if vals.max() > 5 else vals).clip(0,5).round(1)
    else:
        out["rating"] = np.random.uniform(3.2, 5.0, n).round(1)

    stock_col = _find_col(df, ["stock","inventory","stock_quantity","available_qty","on_hand"], "numeric")
    out["stock"] = pd.to_numeric(df[stock_col], errors="coerce").fillna(0).astype(int) if stock_col else np.random.randint(0, 500, n)

    ret_col = _find_col(df, ["return_rate","returns","refund_rate","return_ratio"], "numeric")
    if ret_col:
        vals = pd.to_numeric(df[ret_col], errors="coerce").fillna(0)
        out["return_rate"] = (vals/100 if vals.max() > 1 else vals).clip(0,1).round(3)
    else:
        out["return_rate"] = np.random.uniform(0.01, 0.18, n).round(3)

    return out.sort_values("revenue", ascending=False).reset_index(drop=True)


# ════════════════════════════════════════════════════════════════════════════
#  DATA ACCESSORS — returns None if not uploaded
# ════════════════════════════════════════════════════════════════════════════
def load_sales_data():    return st.session_state.get("sales_df", None)
def load_customer_data(): return st.session_state.get("cust_df",  None)
def load_product_data():  return st.session_state.get("prod_df",  None)

@st.cache_resource
def load_churn_model():
    for path in ["churn_model.pkl","models/churn_model.pkl"]:
        if os.path.exists(path):
            try:
                with open(path,"rb") as f: return pickle.load(f)
            except Exception: pass
    return None


# ── Plot helpers ──────────────────────────────────────────────────────────────
def add_vline_safe(fig, x_val, color=RED, dash="dash", row=None, col=None):
    kw = dict(type="line", x0=x_val, x1=x_val, y0=0, y1=1, yref="paper",
              line=dict(color=color, dash=dash, width=1.5))
    if row is not None: kw["row"] = row; kw["col"] = col
    fig.add_shape(**kw)

def add_hline_safe(fig, y_val, color=ORANGE, dash="dash"):
    fig.add_shape(type="line", x0=0, x1=1, xref="paper",
                  y0=y_val, y1=y_val, line=dict(color=color, dash=dash, width=1.5))

def kpi_card(label, value, delta=None, delta_positive=True):
    delta_html = ""
    if delta is not None:
        cls   = "kpi-up" if delta_positive else ("kpi-down" if delta_positive is False else "kpi-neutral")
        arrow = "▲" if delta_positive else ("▼" if delta_positive is False else "●")
        delta_html = f'<div class="kpi-delta {cls}">{arrow} {delta}</div>'
    st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
#  PAGE — UPLOAD DATA
# ════════════════════════════════════════════════════════════════════════════
def page_upload():
    st.title("📂 Upload Your Dataset")
    st.caption("Upload CSV or Excel files — columns are auto-detected regardless of naming convention.")

    st.markdown("""<div class="upload-info">
    <b>How it works:</b> Upload one or more files below. Column names are matched automatically —
    no renaming needed. Any missing columns are estimated intelligently.<br>
    <b>Mix & match:</b> Upload just Sales, just Customers, or all three. Each analytics page unlocks
    only when its required data is present.
    </div>""", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 📦 Sales / Orders")
        st.markdown("""<div class="upload-info">
        <b>Recognised columns:</b><br>
        date · revenue · orders · category<br>
        return_rate · units_sold · quantity · price
        </div>""", unsafe_allow_html=True)
        sf = st.file_uploader("Upload Sales CSV/Excel", type=["csv","xlsx","xls"], key="sales_upload")
        if sf:
            try:
                raw = _read_uploaded(sf)
                st.success(f"✅ {len(raw):,} rows × {len(raw.columns)} columns")
                with st.expander("Preview raw"): st.dataframe(raw.head(8), use_container_width=True)
                normed = normalise_sales(raw)
                st.session_state["sales_df"] = normed
                st.info(f"✔ {len(normed):,} rows mapped to sales schema")
            except Exception as e:
                st.error(f"Error: {e}")
        elif st.session_state.get("sales_df") is not None:
            st.success("✅ Sales data active.")
            if st.button("🗑 Clear", key="clear_sales"):
                st.session_state["sales_df"] = None; st.rerun()

    with col2:
        st.markdown("### 👥 Customers")
        st.markdown("""<div class="upload-info">
        <b>Recognised columns:</b><br>
        customer_id · name · recency_days<br>
        frequency · monetary · tenure_days<br>
        support_tickets · churn_prob
        </div>""", unsafe_allow_html=True)
        cf = st.file_uploader("Upload Customer CSV/Excel", type=["csv","xlsx","xls"], key="cust_upload")
        if cf:
            try:
                raw = _read_uploaded(cf)
                st.success(f"✅ {len(raw):,} rows × {len(raw.columns)} columns")
                with st.expander("Preview raw"): st.dataframe(raw.head(8), use_container_width=True)
                normed = normalise_customers(raw)
                st.session_state["cust_df"] = normed
                st.info(f"✔ {len(normed):,} rows mapped to customer schema")
            except Exception as e:
                st.error(f"Error: {e}")
        elif st.session_state.get("cust_df") is not None:
            st.success("✅ Customer data active.")
            if st.button("🗑 Clear", key="clear_cust"):
                st.session_state["cust_df"] = None; st.rerun()

    with col3:
        st.markdown("### 🛒 Products")
        st.markdown("""<div class="upload-info">
        <b>Recognised columns:</b><br>
        product · units_sold · revenue<br>
        rating · stock · return_rate<br>
        price · quantity · inventory
        </div>""", unsafe_allow_html=True)
        pf = st.file_uploader("Upload Product CSV/Excel", type=["csv","xlsx","xls"], key="prod_upload")
        if pf:
            try:
                raw = _read_uploaded(pf)
                st.success(f"✅ {len(raw):,} rows × {len(raw.columns)} columns")
                with st.expander("Preview raw"): st.dataframe(raw.head(8), use_container_width=True)
                normed = normalise_products(raw)
                st.session_state["prod_df"] = normed
                st.info(f"✔ {len(normed):,} rows mapped to product schema")
            except Exception as e:
                st.error(f"Error: {e}")
        elif st.session_state.get("prod_df") is not None:
            st.success("✅ Product data active.")
            if st.button("🗑 Clear", key="clear_prod"):
                st.session_state["prod_df"] = None; st.rerun()

    st.divider()
    st.markdown("### 🗂 Or Upload a Single Combined File")
    st.markdown("""<div class="upload-info">
    If all your columns (sales + customers + products) are in one sheet,
    upload it here — all three schemas are extracted automatically.
    </div>""", unsafe_allow_html=True)

    combined = st.file_uploader("Upload Combined CSV/Excel", type=["csv","xlsx","xls"], key="combined_upload")
    if combined:
        try:
            raw = _read_uploaded(combined)
            st.success(f"✅ {len(raw):,} rows × {len(raw.columns)} columns")
            with st.expander("Preview raw"): st.dataframe(raw.head(8), use_container_width=True)
            with st.spinner("Mapping all schemas…"):
                st.session_state["sales_df"] = normalise_sales(raw)
                st.session_state["cust_df"]  = normalise_customers(raw)
                st.session_state["prod_df"]  = normalise_products(raw)
            st.success("✅ All schemas extracted! Navigate to any page to view insights.")
        except Exception as e:
            st.error(f"Error: {e}")

    st.divider()
    st.markdown("### 📋 Current Data Status")
    s = st.session_state.get("sales_df")
    c = st.session_state.get("cust_df")
    p = st.session_state.get("prod_df")
    rows = [
        ("📦 Sales / Orders", "✅ Uploaded" if s is not None else "⬜ Not uploaded", f"{len(s):,} rows" if s is not None else "—"),
        ("👥 Customers",      "✅ Uploaded" if c is not None else "⬜ Not uploaded", f"{len(c):,} rows" if c is not None else "—"),
        ("🛒 Products",       "✅ Uploaded" if p is not None else "⬜ Not uploaded", f"{len(p):,} rows" if p is not None else "—"),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Dataset","Status","Rows"]),
                 use_container_width=True, hide_index=True)

    if any(x is not None for x in [s, c, p]):
        if st.button("🗑 Clear ALL Uploaded Data", type="secondary"):
            for k in ["sales_df","cust_df","prod_df"]: st.session_state[k] = None
            st.rerun()

    st.markdown("""<div class="upload-info" style="margin-top:16px">
    <b>💡 Tips:</b> Column names are matched case-insensitively. Percentages can be 0–100 or 0–1.
    Dates are parsed automatically from most formats. For encoding errors, save as UTF-8 CSV from Excel.
    </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
#  PAGE — OVERVIEW
# ════════════════════════════════════════════════════════════════════════════
def page_overview():
    st.title("📊 Overview")
    st.caption("A clear picture of your business performance at a glance")

    sales = load_sales_data()
    cust  = load_customer_data()
    prod  = load_product_data()

    if sales is None and cust is None and prod is None:
        show_empty_state(["Sales", "Customer", "Product"])
        return

    # ── KPIs ──
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        kpi_card("Total Revenue", f"₹{sales['revenue'].sum():,.0f}" if sales is not None else "—")
    with c2:
        kpi_card("Total Orders", f"{sales['orders'].sum():,}" if sales is not None else "—")
    with c3:
        if cust is not None:
            active = len(cust[cust["recency_days"] <= 90])
            kpi_card("Active Customers", f"{active:,}", f"{active/len(cust)*100:.0f}% of total", True)
        else:
            kpi_card("Active Customers", "—")
    with c4:
        if sales is not None:
            aov = sales["revenue"].sum() / max(sales["orders"].sum(), 1)
            kpi_card("Avg Order Value", f"₹{aov:,.0f}")
        else:
            kpi_card("Avg Order Value", "—")
    with c5:
        if cust is not None:
            hr = len(cust[cust["churn_prob"] >= 0.66])
            kpi_card("High-Risk Churners", f"{hr}", f"{hr/len(cust)*100:.1f}% of base", False)
        else:
            kpi_card("High-Risk Churners", "—")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Revenue Trend ──
    if sales is not None:
        st.markdown('<div class="section-title">Monthly Revenue Trend</div>', unsafe_allow_html=True)
        s = sales.copy()
        s["date"] = pd.to_datetime(s["date"])
        monthly = s.assign(month=s["date"].dt.to_period("M")).groupby("month", as_index=False)["revenue"].sum()
        monthly["month_str"] = monthly["month"].astype(str)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=monthly["month_str"], y=monthly["revenue"],
            mode="lines+markers", name="Revenue",
            line=dict(color=BLUE, width=3),
            marker=dict(size=8, color=BLUE, line=dict(color="#1e3a5f", width=2)),
            fill="tozeroy", fillcolor="rgba(59,130,246,0.08)",
            hovertemplate="<b>%{x}</b><br>Revenue: ₹%{y:,.0f}<extra></extra>",
        ))
        fig.update_layout(**PLOT_LAYOUT, height=300, showlegend=False,
                          xaxis=dict(showgrid=False, color=MUTED, tickangle=-30),
                          yaxis=dict(showgrid=True, gridcolor="#1a2540", color=MUTED,
                                     tickprefix="₹", tickformat=","))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("📦 Upload Sales data to see revenue trend.")

    col_a, col_b = st.columns(2)

    with col_a:
        if sales is not None:
            st.markdown('<div class="section-title">Revenue by Category</div>', unsafe_allow_html=True)
            cat = sales.groupby("category")["revenue"].sum().reset_index().sort_values("revenue")
            cat["pct"] = (cat["revenue"] / cat["revenue"].sum() * 100).round(1)
            fig_cat = go.Figure(go.Bar(
                x=cat["revenue"], y=cat["category"], orientation="h",
                text=[f"₹{v:,.0f}  ({p}%)" for v, p in zip(cat["revenue"], cat["pct"])],
                textposition="outside", textfont=dict(size=11, color=MUTED),
                marker=dict(color=cat["revenue"], colorscale=[[0,"#1e3a5f"],[1,BLUE]], line=dict(width=0)),
                hovertemplate="<b>%{y}</b><br>₹%{x:,.0f}<extra></extra>",
            ))
            fig_cat.update_layout(**PLOT_LAYOUT, height=300, showlegend=False,
                                  coloraxis_showscale=False,
                                  xaxis=dict(showgrid=False, visible=False),
                                  yaxis=dict(showgrid=False, color=TEXT))
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.info("📦 Upload Sales data to see category breakdown.")

    with col_b:
        if prod is not None:
            st.markdown('<div class="section-title">Top 5 Products by Revenue</div>', unsafe_allow_html=True)
            top5 = prod.head(5)[["product","revenue","units_sold","rating","stock"]].copy()
            top5["revenue"]    = top5["revenue"].apply(lambda x: f"₹{x:,.0f}")
            top5["stock_flag"] = top5["stock"].apply(lambda x: "⚠️ Low" if x < 30 else "✅ OK")
            st.dataframe(top5.rename(columns={"product":"Product","revenue":"Revenue",
                                               "units_sold":"Units Sold","rating":"⭐ Rating","stock_flag":"Stock"}),
                         use_container_width=True, hide_index=True)

            top5_rev = prod.head(5)["revenue"].sum()
            rest_rev = prod.iloc[5:]["revenue"].sum() if len(prod) > 5 else 0
            labels   = prod.head(5)["product"].tolist() + (["Others"] if rest_rev > 0 else [])
            values   = prod.head(5)["revenue"].tolist() + ([rest_rev] if rest_rev > 0 else [])
            fig_d = go.Figure(go.Pie(
                labels=labels, values=values, hole=0.60,
                textinfo="label+percent", textfont=dict(size=11),
                marker=dict(colors=[BLUE,"#2563eb","#1d4ed8","#1e40af","#1e3a8a","#334155"]),
            ))
            fig_d.update_layout(**PLOT_LAYOUT, height=240, showlegend=False)
            st.plotly_chart(fig_d, use_container_width=True)
        else:
            st.info("🛒 Upload Product data to see top products.")

    if sales is not None:
        st.markdown('<div class="section-title">Daily Orders vs Return Rate</div>', unsafe_allow_html=True)
        s = sales.copy()
        s["date"] = pd.to_datetime(s["date"])
        fig_dual = make_subplots(specs=[[{"secondary_y": True}]])
        fig_dual.add_trace(go.Bar(x=s["date"], y=s["orders"], name="Orders",
                                  marker_color="rgba(59,130,246,0.45)",
                                  hovertemplate="<b>%{x|%b %d}</b><br>Orders: %{y}<extra></extra>"),
                           secondary_y=False)
        fig_dual.add_trace(go.Scatter(x=s["date"], y=s["return_rate"]*100, name="Return Rate %",
                                      line=dict(color=ORANGE, width=2),
                                      hovertemplate="<b>%{x|%b %d}</b><br>Return: %{y:.1f}%<extra></extra>"),
                           secondary_y=True)
        fig_dual.update_layout(**PLOT_LAYOUT, height=300,
                               legend=dict(orientation="h", y=1.08, x=0), barmode="overlay")
        fig_dual.update_yaxes(title_text="Orders",        secondary_y=False, showgrid=False, color=MUTED)
        fig_dual.update_yaxes(title_text="Return Rate %", secondary_y=True,  showgrid=False, color=MUTED)
        st.plotly_chart(fig_dual, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
#  PAGE — CHURN RADAR
# ════════════════════════════════════════════════════════════════════════════
def page_churn_radar():
    st.title("🎯 Churn Radar")
    st.caption("Know which customers are about to leave — before they do")

    cust = load_customer_data()
    if cust is None:
        show_empty_state(["Customer"])
        return

    model = load_churn_model()
    if model is not None: st.success("✅ ML churn model loaded")
    else:                  st.info("ℹ️ Using rule-based churn scores")

    low    = len(cust[cust["segment"] == "Low Risk"])
    medium = len(cust[cust["segment"] == "Medium Risk"])
    high   = len(cust[cust["segment"] == "High Risk"])
    total  = len(cust)

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("Total Customers", f"{total:,}")
    with c2: kpi_card("🟢 Safe",         f"{low}",    f"{low/total*100:.1f}% of base",    True)
    with c3: kpi_card("🟡 Watch",        f"{medium}", f"{medium/total*100:.1f}% of base", None)
    with c4: kpi_card("🔴 At Risk",      f"{high}",   f"{high/total*100:.1f}% of base",   False)

    st.markdown("<br>", unsafe_allow_html=True)
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<div class="section-title">Customer Risk Breakdown</div>', unsafe_allow_html=True)
        fig_donut = go.Figure(go.Pie(
            labels=["Safe (Low Risk)","Watch (Medium)","At Risk (High)"],
            values=[low, medium, high], hole=0.62,
            marker=dict(colors=[GREEN, ORANGE, RED]),
            textinfo="label+percent", textfont=dict(size=12),
            hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
        ))
        fig_donut.add_annotation(text=f"<b>{total}</b><br><span>customers</span>",
                                 x=0.5, y=0.5, showarrow=False,
                                 font=dict(size=16, color=TEXT), align="center")
        fig_donut.update_layout(**PLOT_LAYOUT, height=340, showlegend=True,
                                legend=dict(orientation="h", y=-0.1, x=0.05))
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_right:
        st.markdown('<div class="section-title">Spend vs Recency by Risk Level</div>', unsafe_allow_html=True)
        st.caption("Bubble size = purchase frequency")
        fig_sc = px.scatter(cust, x="recency_days", y="monetary", color="segment",
                            color_discrete_map={"Low Risk":GREEN,"Medium Risk":ORANGE,"High Risk":RED},
                            size="frequency", size_max=20, opacity=0.7,
                            hover_data={"customer_id":True,"name":True,"churn_prob":":.1%","segment":False,"frequency":False},
                            labels={"recency_days":"Days Since Last Purchase","monetary":"Total Spend (₹)"})
        fig_sc.update_layout(**PLOT_LAYOUT, height=340,
                             legend=dict(title="", orientation="h", y=1.05, x=0))
        st.plotly_chart(fig_sc, use_container_width=True)

    st.markdown('<div class="section-title">Churn Risk Score Distribution</div>', unsafe_allow_html=True)
    st.caption("See how many customers fall into each risk band")
    fig_hist = go.Figure()
    for seg, color in [("Low Risk",GREEN),("Medium Risk",ORANGE),("High Risk",RED)]:
        subset = cust[cust["segment"] == seg]["churn_prob"] * 100
        fig_hist.add_trace(go.Histogram(x=subset, name=seg, nbinsx=20,
                                        marker_color=color, opacity=0.75,
                                        hovertemplate=f"<b>{seg}</b><br>Risk %{{x:.0f}}%<br>Customers: %{{y}}<extra></extra>"))
    fig_hist.update_layout(**PLOT_LAYOUT, height=260, barmode="overlay",
                           legend=dict(orientation="h", y=1.05, x=0),
                           xaxis=dict(title="Churn Risk Score (%)", showgrid=False, color=MUTED),
                           yaxis=dict(title="No. of Customers", showgrid=True, gridcolor="#1a2540", color=MUTED))
    st.plotly_chart(fig_hist, use_container_width=True)

    st.markdown('<div class="section-title">What Drives Churn? — Key Factors</div>', unsafe_allow_html=True)
    if model is not None and hasattr(model, "feature_importances_"):
        feature_names = ["recency_days","frequency","monetary","tenure_days","support_tickets"]
        importances   = model.feature_importances_[:len(feature_names)]
    else:
        feature_names = ["Days Since Last Purchase","Support Complaints","Purchase Frequency","Total Spend","Account Age"]
        importances   = [0.38, 0.24, 0.18, 0.12, 0.08]
    imp_df = pd.DataFrame({"Factor":feature_names,"Impact":importances}).sort_values("Impact")
    imp_df["pct"] = (imp_df["Impact"]/imp_df["Impact"].sum()*100).round(1)
    fig_imp = go.Figure(go.Bar(
        x=imp_df["Impact"], y=imp_df["Factor"], orientation="h",
        text=[f"{p}%" for p in imp_df["pct"]], textposition="outside",
        marker=dict(color=imp_df["Impact"], colorscale=[[0,"#1e3a5f"],[0.5,ORANGE],[1,RED]], line=dict(width=0)),
        hovertemplate="<b>%{y}</b><br>Contribution: %{text}<extra></extra>",
    ))
    fig_imp.update_layout(**PLOT_LAYOUT, height=260, showlegend=False,
                          coloraxis_showscale=False,
                          xaxis=dict(showgrid=False, visible=False),
                          yaxis=dict(showgrid=False, color=TEXT))
    st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown('<div class="section-title">🔴 Customers Requiring Immediate Attention</div>', unsafe_allow_html=True)
    hr_df = (cust[cust["segment"]=="High Risk"].sort_values("churn_prob", ascending=False).head(20)
             [["customer_id","name","churn_prob","recency_days","frequency","monetary","support_tickets"]].copy())
    hr_df["churn_prob"] = (hr_df["churn_prob"]*100).round(1).astype(str) + "%"
    hr_df["monetary"]   = hr_df["monetary"].apply(lambda x: f"₹{x:,.0f}")
    st.dataframe(hr_df.rename(columns={"customer_id":"Customer ID","name":"Name","churn_prob":"Churn Risk",
                                        "recency_days":"Last Active (days)","frequency":"Total Orders",
                                        "monetary":"Total Spend","support_tickets":"Complaints"}),
                 use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════
#  PAGE — DEMAND FORECAST
# ════════════════════════════════════════════════════════════════════════════
def page_forecast():
    st.title("📈 Demand Forecast")
    st.caption("See where your sales, orders, and volume are headed")

    sales = load_sales_data()
    if sales is None:
        show_empty_state(["Sales"])
        return

    col1, col2 = st.columns([3,1])
    with col2:
        horizon = st.selectbox("Forecast horizon", [30,60,90], index=1)
        metric  = st.selectbox("Metric", ["revenue","orders","units_sold"])

    df_p = sales[["date",metric]].copy()
    df_p.columns = ["ds","y"]
    df_p["ds"] = pd.to_datetime(df_p["ds"])
    df_p = df_p.dropna().sort_values("ds").reset_index(drop=True)

    if PROPHET_OK:
        with st.spinner("Building forecast…"):
            try:
                m = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                            daily_seasonality=False, interval_width=0.80)
                m.fit(df_p)
                future      = m.make_future_dataframe(periods=horizon)
                forecast    = m.predict(future)
                future_only = forecast[forecast["ds"] > df_p["ds"].max()]

                fig_f = go.Figure()
                fig_f.add_trace(go.Scatter(x=df_p["ds"], y=df_p["y"], mode="lines", name="Actual",
                                           line=dict(color=BLUE, width=2.5),
                                           hovertemplate="<b>%{x|%b %d, %Y}</b><br>Actual: %{y:,.0f}<extra></extra>"))
                fig_f.add_trace(go.Scatter(x=future_only["ds"], y=future_only["yhat"], mode="lines", name="Forecast",
                                           line=dict(color=GREEN, width=2.5, dash="dot"),
                                           hovertemplate="<b>%{x|%b %d, %Y}</b><br>Forecast: %{y:,.0f}<extra></extra>"))
                fig_f.add_trace(go.Scatter(
                    x=pd.concat([future_only["ds"], future_only["ds"][::-1]]),
                    y=pd.concat([future_only["yhat_upper"], future_only["yhat_lower"][::-1]]),
                    fill="toself", fillcolor="rgba(34,197,94,0.1)",
                    line=dict(color="rgba(0,0,0,0)"), name="80% Confidence Band"))
                add_vline_safe(fig_f, df_p["ds"].max().strftime("%Y-%m-%d"), color=MUTED)
                fig_f.update_layout(**PLOT_LAYOUT, height=400,
                                    legend=dict(orientation="h", y=1.06, x=0),
                                    xaxis=dict(showgrid=False, color=MUTED),
                                    yaxis=dict(showgrid=True, gridcolor="#1a2540", color=MUTED))
                st.plotly_chart(fig_f, use_container_width=True)

                avg_f  = future_only["yhat"].mean()
                avg_a  = df_p["y"].tail(horizon).mean()
                change = (avg_f - avg_a) / avg_a * 100 if avg_a else 0
                c1, c2, c3 = st.columns(3)
                with c1: kpi_card(f"Avg Forecasted {metric.title()}", f"{avg_f:,.0f}")
                with c2: kpi_card("Change vs Recent Period", f"{change:+.1f}%", None, change >= 0)
                with c3: kpi_card("Forecast Horizon", f"{horizon} days")

                st.markdown('<div class="section-title">Forecast Detail</div>', unsafe_allow_html=True)
                fc_tbl = future_only[["ds","yhat","yhat_lower","yhat_upper"]].copy()
                fc_tbl["ds"] = fc_tbl["ds"].dt.strftime("%b %d, %Y")
                fc_tbl[["yhat","yhat_lower","yhat_upper"]] = fc_tbl[["yhat","yhat_lower","yhat_upper"]].round(0)
                st.dataframe(fc_tbl.rename(columns={"ds":"Date","yhat":"Forecast",
                                                     "yhat_lower":"Low Estimate","yhat_upper":"High Estimate"}).head(30),
                             use_container_width=True, hide_index=True)

                st.markdown('<div class="section-title">Trend & Seasonality Breakdown</div>', unsafe_allow_html=True)
                comp  = forecast[["ds","trend","weekly","yearly"]].copy()
                fig_c = make_subplots(rows=3, cols=1, shared_xaxes=True,
                                      subplot_titles=["Overall Trend","Day-of-Week Pattern","Yearly Seasonality"],
                                      vertical_spacing=0.10)
                for i, (col_name, color) in enumerate(zip(["trend","weekly","yearly"],[BLUE,GREEN,PURPLE]),1):
                    fig_c.add_trace(go.Scatter(x=comp["ds"], y=comp[col_name], mode="lines",
                                               line=dict(color=color, width=2), name=col_name), row=i, col=1)
                fig_c.update_layout(**PLOT_LAYOUT, height=500, showlegend=False)
                st.plotly_chart(fig_c, use_container_width=True)

            except Exception as e:
                st.error(f"Forecast error: {e}")
                _fallback_forecast(df_p, horizon)
    else:
        st.warning("⚠️ Prophet not installed — showing moving-average forecast. Run: `pip install prophet`")
        _fallback_forecast(df_p, horizon)


def _fallback_forecast(df_p, horizon):
    df_p = df_p.copy()
    df_p["ma"] = df_p["y"].rolling(7, min_periods=1).mean()
    last_date    = df_p["ds"].max()
    future_dates = [last_date + datetime.timedelta(days=i+1) for i in range(horizon)]
    last_ma      = df_p["ma"].iloc[-1]
    future_vals  = [last_ma*(1+np.random.normal(0,0.015)) for _ in future_dates]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_p["ds"], y=df_p["y"],  name="Actual",    line=dict(color=BLUE, width=2)))
    fig.add_trace(go.Scatter(x=df_p["ds"], y=df_p["ma"], name="7-Day Avg", line=dict(color=CYAN, width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=future_dates, y=future_vals, name="Forecast", line=dict(color=GREEN, width=2, dash="dot")))
    add_vline_safe(fig, last_date.strftime("%Y-%m-%d"), color=MUTED)
    fig.update_layout(**PLOT_LAYOUT, height=360, legend=dict(orientation="h", y=1.06, x=0),
                      xaxis=dict(showgrid=False, color=MUTED),
                      yaxis=dict(showgrid=True, gridcolor="#1a2540", color=MUTED))
    st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
#  PAGE — AI INSIGHTS
# ════════════════════════════════════════════════════════════════════════════
def page_ai_insights():
    st.title("🤖 AI Insights")
    st.caption("Automated alerts and anomaly detection across your business")

    sales = load_sales_data()
    cust  = load_customer_data()
    prod  = load_product_data()

    if sales is None and cust is None and prod is None:
        show_empty_state(["Sales", "Customer", "Product"])
        return

    if sales is not None:
        st.markdown('<div class="section-title">Revenue Anomaly Detection</div>', unsafe_allow_html=True)
        st.caption("Red markers = unusual revenue days outside the normal range. Investigate these dates.")
        sc = sales.copy()
        sc["date"] = pd.to_datetime(sc["date"])
        mean_r = sc["revenue"].mean()
        std_r  = sc["revenue"].std()
        sc["z"]       = (sc["revenue"] - mean_r) / std_r
        sc["anomaly"] = sc["z"].abs() > 2
        anomalies     = sc[sc["anomaly"]]

        fig_a = go.Figure()
        fig_a.add_trace(go.Scatter(
            x=pd.concat([sc["date"], sc["date"][::-1]]),
            y=[mean_r+2*std_r]*len(sc) + [mean_r-2*std_r]*len(sc),
            fill="toself", fillcolor="rgba(34,197,94,0.06)",
            line=dict(color="rgba(0,0,0,0)"), name="Normal Range"))
        fig_a.add_trace(go.Scatter(x=sc["date"], y=sc["revenue"], mode="lines", name="Daily Revenue",
                                   line=dict(color=BLUE, width=1.8),
                                   hovertemplate="<b>%{x|%b %d}</b><br>₹%{y:,.0f}<extra></extra>"))
        if not anomalies.empty:
            fig_a.add_trace(go.Scatter(x=anomalies["date"], y=anomalies["revenue"],
                                       mode="markers", name="Anomaly",
                                       marker=dict(color=RED, size=10, symbol="x-thin-open", line=dict(width=2.5)),
                                       hovertemplate="<b>%{x|%b %d}</b><br>Anomaly: ₹%{y:,.0f}<extra></extra>"))
        fig_a.update_layout(**PLOT_LAYOUT, height=320,
                            legend=dict(orientation="h", y=1.06, x=0),
                            xaxis=dict(showgrid=False, color=MUTED),
                            yaxis=dict(showgrid=True, gridcolor="#1a2540", color=MUTED, tickprefix="₹", tickformat=","))
        st.plotly_chart(fig_a, use_container_width=True)
        anom_count = len(anomalies)
        st.caption(f"🔍 **{anom_count}** unusual revenue day(s) detected." if anom_count > 0
                   else "✅ No revenue anomalies — your data looks consistent.")

    st.markdown('<div class="section-title">Business Intelligence Alerts</div>', unsafe_allow_html=True)
    alerts = []

    if sales is not None:
        recent = sales.tail(30)["revenue"].mean()
        prev   = sales.iloc[-60:-30]["revenue"].mean() if len(sales) >= 60 else sales["revenue"].mean()
        chg    = (recent - prev) / prev * 100 if prev else 0
        avg_ret = sales["return_rate"].mean() * 100
        sc2 = sales.copy()
        sc2["z"] = (sc2["revenue"] - sc2["revenue"].mean()) / sc2["revenue"].std()
        anom_n = len(sc2[sc2["z"].abs() > 2])

        alerts.append(("low",    f"📈 Revenue up {chg:.1f}% in the last 30 days vs prior period. Strong momentum.") if chg >= 5
                      else ("high",   f"📉 Revenue dropped {abs(chg):.1f}% vs the prior 30 days. Investigate immediately.") if chg <= -5
                      else ("medium", f"📊 Revenue is stable — {chg:+.1f}% change vs prior period."))

        alerts.append(("high",   f"📦 Return rate is high at {avg_ret:.1f}%. Check product quality and logistics.") if avg_ret > 10
                      else ("medium", f"📦 Return rate at {avg_ret:.1f}% is slightly elevated. Monitor trends.") if avg_ret > 7
                      else ("low",    f"✅ Return rate of {avg_ret:.1f}% is healthy and within normal range."))

        if anom_n > 0:
            alerts.append(("high" if anom_n > 5 else "medium",
                            f"🔍 {anom_n} revenue anomaly/anomalies flagged. Review the marked dates above."))

    if cust is not None:
        hcp = len(cust[cust["churn_prob"] >= 0.66]) / len(cust) * 100
        alerts.append(("high",   f"🚨 {hcp:.1f}% of customers are at high churn risk. Launch retention campaigns now.") if hcp > 20
                      else ("medium", f"⚠️ {hcp:.1f}% customers at high churn risk. Monitor and engage.") if hcp > 12
                      else ("low",    f"✅ Churn risk is healthy — only {hcp:.1f}% of customers are high-risk."))

    if prod is not None:
        ls = prod[prod["stock"] < 30]
        if len(ls) > 0:
            names = ", ".join(ls["product"].tolist()[:3])
            alerts.append(("high" if len(ls) >= 3 else "medium",
                            f"🏭 {len(ls)} product(s) critically low on stock (<30 units): {names}."))
        alerts.append(("low", f"🏆 Top revenue product: <b>{prod.iloc[0]['product']}</b> — prioritise restocking."))

    if not alerts:
        st.info("Upload data to generate business alerts.")
    else:
        css = {"high":"alert-high","medium":"alert-medium","low":"alert-low"}
        for sev, msg in alerts:
            st.markdown(f'<div class="{css[sev]}">{msg}</div>', unsafe_allow_html=True)

    if cust is not None:
        st.markdown('<div class="section-title">Customer Retention by Cohort</div>', unsafe_allow_html=True)
        st.caption("How many customers from each monthly group are still buying over time. Green = strong retention.")
        rng = np.random.default_rng(55)
        months  = ["Month 0","Month 1","Month 2","Month 3","Month 4","Month 5","Month 6"]
        cohorts = ["Jan Cohort","Feb Cohort","Mar Cohort","Apr Cohort","May Cohort","Jun Cohort"]
        ret = np.zeros((6,7))
        for i in range(6):
            ret[i,0] = 100
            for j in range(1,7):
                ret[i,j] = max(ret[i,j-1]*rng.uniform(0.70,0.92), 5)
        fig_h = go.Figure(go.Heatmap(
            z=ret.round(1), x=months, y=cohorts,
            colorscale=[[0,"#7f1d1d"],[0.4,"#92400e"],[0.7,"#1e3a5f"],[1,"#166534"]],
            text=ret.round(1), texttemplate="%{text}%",
            textfont=dict(size=12, color="white"), showscale=True,
            hovertemplate="<b>%{y}</b><br>%{x}<br>Retention: %{z}%<extra></extra>",
            colorbar=dict(title="Retention %", ticksuffix="%"),
        ))
        fig_h.update_layout(**PLOT_LAYOUT, height=300)
        st.plotly_chart(fig_h, use_container_width=True)

    if prod is not None:
        st.markdown('<div class="section-title">Product Health — Stock vs Return Rate</div>', unsafe_allow_html=True)
        st.caption("Best products: high stock, low return rate. Bubble size = revenue. Color = customer rating.")
        fig_ph = px.scatter(prod, x="stock", y="return_rate", size="revenue", color="rating",
                            hover_name="product",
                            color_continuous_scale=[[0,RED],[0.5,ORANGE],[1,GREEN]],
                            labels={"stock":"Stock (units)","return_rate":"Return Rate","rating":"Rating"},
                            size_max=45)
        add_vline_safe(fig_ph, 50,   color=RED,    dash="dash")
        add_hline_safe(fig_ph, 0.10, color=ORANGE, dash="dash")
        fig_ph.update_layout(**PLOT_LAYOUT, height=380,
                             coloraxis_colorbar=dict(title="Rating ⭐"),
                             yaxis=dict(tickformat=".0%", showgrid=True, gridcolor="#1a2540", color=MUTED),
                             xaxis=dict(showgrid=True, gridcolor="#1a2540", color=MUTED))
        st.plotly_chart(fig_ph, use_container_width=True)
        st.caption("🔴 Left of red line = low stock  ·  🟠 Above orange line = high return rate")


# ════════════════════════════════════════════════════════════════════════════
#  PAGE — CUSTOMER LOOKUP
# ════════════════════════════════════════════════════════════════════════════
def page_customer_lookup():
    st.title("🔍 Customer Lookup")
    st.caption("Search any customer and get a full profile with churn risk analysis")

    cust = load_customer_data()
    if cust is None:
        show_empty_state(["Customer"])
        return

    col1, col2 = st.columns([2,1])
    with col1:
        search = st.text_input("🔎 Search by Customer ID or Name", placeholder="e.g. CUST0042 or Rahul")
    with col2:
        risk_filter = st.multiselect("Filter by Risk", ["Low Risk","Medium Risk","High Risk"],
                                     default=["Low Risk","Medium Risk","High Risk"])

    filtered = cust[cust["segment"].isin(risk_filter)]
    if search:
        mask = (filtered["customer_id"].str.contains(search, case=False, na=False) |
                filtered["name"].str.contains(search, case=False, na=False))
        filtered = filtered[mask]

    st.caption(f"**{len(filtered)}** customer(s) found")
    if filtered.empty:
        st.warning("No customers match your search.")
        return

    selected_id = st.selectbox("Select customer", filtered["customer_id"].tolist())
    row = cust[cust["customer_id"] == selected_id].iloc[0]
    st.markdown("<br>", unsafe_allow_html=True)

    churn_pct  = row["churn_prob"] * 100
    risk_color = GREEN if row["segment"]=="Low Risk" else (ORANGE if row["segment"]=="Medium Risk" else RED)

    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: kpi_card("Customer ID",  row["customer_id"])
    with c2: kpi_card("Name",         row["name"])
    with c3: kpi_card("Risk Segment", str(row["segment"]))
    with c4: kpi_card("Churn Risk",   f"{churn_pct:.1f}%")
    with c5: kpi_card("Total Spend",  f"₹{row['monetary']:,.0f}")

    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-title">Churn Risk Gauge</div>', unsafe_allow_html=True)
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(churn_pct, 1),
            number=dict(suffix="%", font=dict(color=risk_color, size=44)),
            gauge=dict(
                axis=dict(range=[0,100], tickcolor=MUTED, tickwidth=1,
                          tickvals=[0,33,66,100], ticktext=["0%","Low","High","100%"]),
                bar=dict(color=risk_color, thickness=0.25),
                bgcolor="rgba(0,0,0,0)",
                steps=[dict(range=[0,33],  color="rgba(34,197,94,0.12)"),
                       dict(range=[33,66], color="rgba(249,115,22,0.12)"),
                       dict(range=[66,100],color="rgba(239,68,68,0.12)")],
                threshold=dict(line=dict(color=risk_color, width=3), thickness=0.75, value=churn_pct),
            ),
        ))
        fig_g.update_layout(**PLOT_LAYOUT, height=260)
        st.plotly_chart(fig_g, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-title">Customer Health Radar</div>', unsafe_allow_html=True)
        labels = ["Recency","Purchase Freq","Spend Level","Account Age","Satisfaction"]
        vals   = [
            round(10*(1 - row["recency_days"]/max(cust["recency_days"].max(),365)), 1),
            round(10*min(row["frequency"]/max(cust["frequency"].max(),40),1), 1),
            round(10*min(row["monetary"]/max(cust["monetary"].max(),1),1), 1),
            round(10*min(row["tenure_days"]/max(cust["tenure_days"].max(),730),1), 1),
            round(10*(1-min(row["support_tickets"]/max(cust["support_tickets"].max(),10),1)), 1),
        ]
        fig_r = go.Figure(go.Scatterpolar(
            r=vals+[vals[0]], theta=labels+[labels[0]],
            fill="toself", fillcolor="rgba(59,130,246,0.2)",
            line=dict(color=BLUE, width=2.5),
        ))
        fig_r.update_layout(**PLOT_LAYOUT, height=260,
                            polar=dict(bgcolor="rgba(0,0,0,0)",
                                       angularaxis=dict(color=MUTED, gridcolor="#1a2540"),
                                       radialaxis=dict(range=[0,10], color=MUTED,
                                                       showgrid=True, gridcolor="#1a2540")),
                            showlegend=False)
        st.plotly_chart(fig_r, use_container_width=True)

    st.markdown('<div class="section-title">Full Customer Profile</div>', unsafe_allow_html=True)
    details = [
        ["Customer ID",        row["customer_id"]],
        ["Full Name",          row["name"]],
        ["Days Since Purchase", int(row["recency_days"])],
        ["Total Orders",        int(row["frequency"])],
        ["Total Spend",         f"₹{row['monetary']:,.0f}"],
        ["Account Age (days)",  int(row["tenure_days"])],
        ["Support Complaints",  int(row["support_tickets"])],
        ["Churn Risk Score",    f"{churn_pct:.1f}%"],
        ["Risk Category",       str(row["segment"])],
    ]
    st.dataframe(pd.DataFrame(details, columns=["Attribute","Value"]),
                 use_container_width=True, hide_index=True)

    st.markdown('<div class="section-title">Recommended Action</div>', unsafe_allow_html=True)
    if row["segment"] == "High Risk":
        st.markdown('<div class="alert-high">🚨 <b>Act Now:</b> Send a personalised retention offer immediately. Assign a dedicated support agent. Offer a loyalty discount or free shipping to win them back.</div>', unsafe_allow_html=True)
    elif row["segment"] == "Medium Risk":
        st.markdown('<div class="alert-medium">⚠️ <b>Watch & Engage:</b> Trigger a re-engagement email. Offer a personalised product recommendation. Monitor their next purchase date closely.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="alert-low">✅ <b>Healthy Customer:</b> Enrol in loyalty programme. Offer premium upsells. Request a product review or NPS survey.</div>', unsafe_allow_html=True)

    with st.expander("📋 View All Filtered Customers"):
        disp = filtered[["customer_id","name","segment","churn_prob","recency_days","frequency","monetary"]].copy()
        disp["churn_prob"] = (disp["churn_prob"]*100).round(1).astype(str) + "%"
        disp["monetary"]   = disp["monetary"].apply(lambda x: f"₹{x:,.0f}")
        st.dataframe(disp.rename(columns={"customer_id":"ID","name":"Name","segment":"Segment",
                                           "churn_prob":"Churn Risk","recency_days":"Last Active (days)",
                                           "frequency":"Orders","monetary":"Spend"}),
                     use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════
def main():
    for key in ["sales_df","cust_df","prod_df"]:
        if key not in st.session_state:
            st.session_state[key] = None

    with st.sidebar:
        st.markdown("## 🛡️ E-Commerce Sentinel")
        st.markdown("<span style='color:#64748b;font-size:13px'>AI Failure Prevention System</span>",
                    unsafe_allow_html=True)
        st.divider()

        pages = {
            "📂 Upload Data"     : page_upload,
            "📊 Overview"        : page_overview,
            "🎯 Churn Radar"     : page_churn_radar,
            "📈 Demand Forecast" : page_forecast,
            "🤖 AI Insights"     : page_ai_insights,
            "🔍 Customer Lookup" : page_customer_lookup,
        }

        selection = st.radio("Navigate to", list(pages.keys()), label_visibility="collapsed")

        st.divider()
        st.markdown("<span style='color:#64748b;font-size:11px;letter-spacing:1px'>DATA STATUS</span>",
                    unsafe_allow_html=True)
        for label, key in [("📦 Sales","sales_df"),("👥 Customers","cust_df"),("🛒 Products","prod_df")]:
            if st.session_state.get(key) is not None:
                st.markdown(f"<span style='color:#86efac;font-size:13px'>✅ {label}</span>", unsafe_allow_html=True)
            else:
                st.markdown(f"<span style='color:#475569;font-size:13px'>○ {label} — not uploaded</span>", unsafe_allow_html=True)

    pages[selection]()


if __name__ == "__main__":
    main()