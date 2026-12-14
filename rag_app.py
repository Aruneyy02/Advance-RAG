"""
Atlas | Document Q&A (RAG) - Streamlit + Groq.

Run:
    pip install streamlit groq pypdf scikit-learn numpy
    export GROQ_API_KEY="your_key"      # or put it in .streamlit/secrets.toml
    streamlit run rag_app.py

Pipeline: upload -> extract text -> overlapping chunks -> TF-IDF index (word + bigram)
-> cosine retrieval -> grounded prompt with numbered sources -> streamed answer.
"""

import hashlib
import html
import io
import os
import re
from collections import deque
from dataclasses import dataclass

import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Atlas | Document Q&A",
    layout="wide",
    initial_sidebar_state="expanded",
)

EXCLUDED_MODEL_KEYS = ("whisper", "tts", "guard", "safeguard", "orpheus")
DEFAULT_MODEL = "llama-3.1-8b-instant"
NAV_ITEMS = [
    ("Chat", ":material/chat_bubble_outline:"),
    ("Documents", ":material/description:"),
    ("History", ":material/history:"),
    ("Settings", ":material/settings:"),
]

# --------------------------------------------------------------------------- #
# Design System CSS (Light SaaS Workspace + Dark Navy Sidebar, Inter font)
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --sidebar-bg: #101D3B;
  --sidebar-input: #1C2B49;
  --sidebar-text: #F8FAFC;
  --sidebar-muted: #94A3B8;
  --sidebar-border: #334155;

  --primary: #1D4ED8;
  --primary-active: #2048CC;
  --primary-hover: #1E40AF;
  --primary-soft: #DBEAFE;

  --workspace-bg: #F8F9FC;
  --header-bg: #F1F3FA;
  --card-bg: #FFFFFF;
  --text-primary: #0F172A;
  --text-secondary: #64748B;
  --border-main: #E2E8F0;
  --border-input: #CBD5E1;

  --success: #16A34A;
  --success-bg: #DCFCE7;
  --danger: #EF4444;
  --danger-bg: #FEE2E2;
  --purple: #7C3AED;
  --purple-bg: #EDE9FE;
  --teal: #0D9488;
  --teal-bg: #CCFBF1;

  --radius-sm: 8px;
  --radius-md: 10px;
  --radius-card: 12px;
  --radius-lg: 16px;

  --shadow-xs: 0 1px 2px rgba(15, 23, 42, 0.04);
  --shadow-sm: 0 2px 8px rgba(15, 23, 42, 0.05);
  --shadow-composer: 0 4px 16px rgba(15, 23, 42, 0.07);
}

html, body, .stApp, button, input, textarea, select,
.stMarkdown p, .stMarkdown li, [data-testid="stSidebar"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
  -webkit-font-smoothing: antialiased;
}

.stApp {
  background-color: var(--workspace-bg);
  color: var(--text-primary);
  overflow-x: hidden;
}

/* Keep Streamlit's sidebar expand/collapse button accessible while hiding top chrome clutter */
header[data-testid="stHeader"] {
  background: transparent;
  height: 0;
  pointer-events: none;
}

header[data-testid="stHeader"] button {
  pointer-events: auto;
}

#MainMenu, footer {
  visibility: hidden;
}

.stMainBlockContainer,
.block-container {
  padding-top: 0 !important;
  padding-bottom: 0 !important;
  padding-left: 0 !important;
  padding-right: 0 !important;
  max-width: 100% !important;
  width: 100% !important;
}

/* Remove extra horizontal gutter and top gap above the header */
.stMain > div {
  padding-left: 0 !important;
  padding-right: 0 !important;
  padding-top: 0 !important;
}

.stMainBlockContainer > div > div[data-testid="stVerticalBlock"] {
  gap: 0 !important;
}

/* ------------------------------------------------------------------------- */
/* Left Navigation Sidebar (#101D3B, ~18% / 260-285px)                       */
/* ------------------------------------------------------------------------- */
section[data-testid="stSidebar"] {
  background-color: var(--sidebar-bg) !important;
  border-right: 1px solid var(--sidebar-border) !important;
  width: clamp(260px, 18vw, 286px) !important;
  min-width: 260px !important;
}

section[data-testid="stSidebar"] > div:first-child {
  padding: 16px 16px 14px 16px;
}

section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
  display: flex;
  flex-direction: column;
  padding-top: 0.4rem !important;
}

section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
  gap: 0.45rem !important;
}

section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span {
  color: var(--sidebar-text);
}

.sidebar-brand {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 2px 6px 12px 6px;
}

.atlas-wordmark {
  font-size: 28px;
  font-weight: 700;
  line-height: 1.1;
  color: var(--sidebar-text);
  letter-spacing: -0.02em;
}

/* Sidebar Nav Buttons: 44px height, 10px radius, 16px px, 14px gap, LEFT-aligned */
section[data-testid="stSidebar"] div[data-testid="stButton"] > button {
  min-height: 42px !important;
  height: 42px !important;
  padding: 0 16px !important;
  border-radius: var(--radius-md) !important;
  display: flex !important;
  align-items: center !important;
  justify-content: flex-start !important;
  text-align: left !important;
  width: 100% !important;
  gap: 14px !important;
  font-size: 15px !important;
  font-weight: 500 !important;
  box-shadow: none !important;
  transition: background-color 0.15s ease, color 0.15s ease;
}

section[data-testid="stSidebar"] div[data-testid="stButton"] > button > div {
  display: flex !important;
  align-items: center !important;
  justify-content: flex-start !important;
  width: 100% !important;
  gap: 14px !important;
}

section[data-testid="stSidebar"] div[data-testid="stButton"] > button p {
  margin: 0 !important;
  text-align: left !important;
  font-size: 15px !important;
  font-weight: 500 !important;
}

section[data-testid="stSidebar"] div[data-testid="stButton"] > button span[data-testid="stIconMaterial"] {
  font-size: 20px !important;
}

section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"],
section[data-testid="stSidebar"] div[data-testid="stButton"] > button[data-testid="stBaseButton-primary"] {
  background-color: var(--primary-active) !important;
  border: 1px solid var(--primary-active) !important;
  color: #FFFFFF !important;
}

section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"]:hover,
section[data-testid="stSidebar"] div[data-testid="stButton"] > button[data-testid="stBaseButton-primary"]:hover {
  background-color: var(--primary-hover) !important;
  border-color: var(--primary-hover) !important;
}

section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="secondary"],
section[data-testid="stSidebar"] div[data-testid="stButton"] > button[data-testid="stBaseButton-secondary"] {
  background-color: transparent !important;
  border: 1px solid transparent !important;
  color: #CBD5E1 !important;
}

section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="secondary"]:hover,
section[data-testid="stSidebar"] div[data-testid="stButton"] > button[data-testid="stBaseButton-secondary"]:hover {
  background-color: rgba(255, 255, 255, 0.06) !important;
  color: var(--sidebar-text) !important;
}

/* Prevent Streamlit markdown negative-margin collapse inside sidebar */
section[data-testid="stSidebar"] [data-testid="stElementContainer"],
section[data-testid="stSidebar"] [data-testid="stMarkdown"],
section[data-testid="stSidebar"] [data-testid="stMarkdown"] > div,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
  overflow: visible !important;
  margin-bottom: 0 !important;
}

.sidebar-divider {
  height: 1px;
  background-color: var(--sidebar-border);
  margin: 8px 0 10px 0;
}

.config-heading {
  font-size: 13px;
  font-weight: 500;
  color: var(--sidebar-muted);
  margin: 0 0 4px 2px;
  line-height: 1.4;
}

.cfg-label {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 14px;
  font-weight: 500;
  color: #CBD5E1;
  padding: 6px 0 4px 2px;
  margin: 0;
  line-height: 1.4;
}

.cfg-label-left {
  display: inline-flex;
  align-items: center;
  gap: 8px;
}

.cfg-temp-val {
  color: var(--sidebar-text);
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}

/* Hide Streamlit's duplicate thumb value above temperature slider */
section[data-testid="stSidebar"] [data-testid="stSliderThumbValue"] {
  display: none !important;
}

section[data-testid="stSidebar"] [data-testid="stSliderTickBarMin"],
section[data-testid="stSidebar"] [data-testid="stSliderTickBarMax"] {
  display: none !important;
}

/* Sidebar Inputs (#1C2B49, #334155 border, 40px height, 8px radius) */
section[data-testid="stSidebar"] [data-baseweb="input"],
section[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background-color: var(--sidebar-input) !important;
  border: 1px solid var(--sidebar-border) !important;
  border-radius: var(--radius-sm) !important;
  min-height: 40px !important;
  color: var(--sidebar-text) !important;
}

section[data-testid="stSidebar"] [data-baseweb="input"] input {
  color: var(--sidebar-text) !important;
  font-size: 14px !important;
  padding-left: 12px !important;
  padding-right: 12px !important;
}

section[data-testid="stSidebar"] [data-baseweb="select"] span,
section[data-testid="stSidebar"] [data-baseweb="select"] div {
  color: var(--sidebar-text) !important;
  font-size: 14px !important;
}

section[data-testid="stSidebar"] [data-baseweb="input"]:focus-within,
section[data-testid="stSidebar"] [data-baseweb="select"] > div:focus-within {
  border-color: #3B82F6 !important;
}

/* Blue Temperature Slider with Light Thumb */
section[data-testid="stSidebar"] [data-baseweb="slider"] div[role="slider"] {
  background-color: var(--sidebar-text) !important;
  border: 2px solid #3B82F6 !important;
  width: 14px !important;
  height: 14px !important;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] {
  background-color: rgba(28, 43, 73, 0.55) !important;
  border: 1px solid var(--sidebar-border) !important;
  border-radius: var(--radius-sm) !important;
  margin-top: 4px;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] summary {
  color: #CBD5E1 !important;
  font-size: 13px !important;
  font-weight: 500 !important;
}

/* Bottom Sidebar Brand Card */
.sidebar-brand-card {
  position: relative;
  overflow: hidden;
  margin-top: 12px;
  padding: 14px 16px;
  border-radius: 14px;
  background: linear-gradient(155deg, #162B5A 0%, #173570 100%);
  border: 1px solid rgba(59, 130, 246, 0.28);
}

.sidebar-brand-wave {
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  width: 100%;
  height: 36px;
  pointer-events: none;
}

.brand-card-top {
  position: relative;
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 8px;
}

.brand-card-icon {
  width: 34px;
  height: 34px;
  border-radius: 9px;
  background: rgba(59, 130, 246, 0.28);
  border: 1px solid rgba(147, 197, 253, 0.25);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.brand-card-title {
  font-size: 15px;
  font-weight: 700;
  color: #FFFFFF;
  line-height: 1.15;
}

.brand-card-sub {
  font-size: 12px;
  font-weight: 500;
  color: #BFDBFE;
  margin-top: 1px;
}

.brand-card-desc {
  position: relative;
  margin: 0;
  font-size: 12.5px;
  line-height: 1.4;
  color: #E2E8F0;
}

/* ------------------------------------------------------------------------- */
/* Application Header (#F1F3FA, 72-80px height, 32px px, 1px #E2E8F0 bottom) */
/* ------------------------------------------------------------------------- */
.app-header-left {
  display: flex;
  align-items: center;
  gap: 12px;
}

.header-accent-bar {
  width: 3px;
  height: 22px;
  border-radius: 2px;
  background-color: var(--primary);
  flex-shrink: 0;
}

.header-title {
  font-size: 22px !important;
  font-weight: 600 !important;
  color: var(--text-primary) !important;
  margin: 0 !important;
  line-height: 1.25 !important;
  white-space: nowrap;
}

/* Header Action Row spanning full main width */
.st-key-app_header_bar {
  background-color: var(--header-bg);
  border-bottom: 1px solid var(--border-main);
  min-height: 74px;
  padding: 14px 28px 14px 32px;
  display: flex;
  justify-content: center;
}

/* Keep header buttons crisp & single-line */
.st-key-app_header_bar button {
  white-space: nowrap !important;
  min-height: 36px !important;
  padding: 0 12px !important;
}

/* ------------------------------------------------------------------------- */
/* Main Workspace & Right Document Panel Proportions                         */
/* ------------------------------------------------------------------------- */
div[data-testid="stHorizontalBlock"]:has(.doc-panel-anchor) {
  gap: 0 !important;
}

div[data-testid="stHorizontalBlock"]:has(.doc-panel-anchor) > div[data-testid="stColumn"]:nth-child(2) {
  background-color: var(--workspace-bg);
  border-left: 1px solid var(--border-main);
  padding: 20px !important;
  min-height: calc(100vh - 76px);
}

div[data-testid="stHorizontalBlock"]:has(.doc-panel-anchor) > div[data-testid="stColumn"]:nth-child(1) {
  padding: 16px 28px 12px 28px !important;
  position: relative;
}

/* ------------------------------------------------------------------------- */
/* Welcome Screen (Centered, 150px SVG doc, 32px heading, 3 feature cards)   */
/* ------------------------------------------------------------------------- */
.welcome-stage {
  position: relative;
  min-height: calc(100vh - 208px);
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 12px 16px 32px 16px;
  overflow: hidden;
  border-radius: var(--radius-lg);
}

.welcome-waves {
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  width: 100%;
  height: 150px;
  pointer-events: none;
  z-index: 0;
}

.welcome-content {
  position: relative;
  z-index: 1;
  display: flex;
  flex-direction: column;
  align-items: center;
  width: 100%;
}

.welcome-svg-wrap {
  margin-bottom: 16px;
}

.welcome-heading {
  font-size: 32px !important;
  font-weight: 700 !important;
  line-height: 1.2 !important;
  color: var(--text-primary) !important;
  margin: 0 0 10px 0 !important;
  letter-spacing: -0.02em !important;
}

.welcome-heading span {
  color: var(--primary) !important;
}

.welcome-sub {
  font-size: 15px !important;
  font-weight: 400 !important;
  line-height: 1.55 !important;
  color: var(--text-secondary) !important;
  max-width: 540px;
  margin: 0 0 24px 0 !important;
}

.feature-cards-row {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 18px;
  width: 100%;
  max-width: 660px;
}

.f-card {
  background-color: var(--card-bg);
  border: 1px solid var(--border-main);
  border-radius: var(--radius-lg);
  padding: 20px 16px;
  min-height: 138px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  box-shadow: var(--shadow-xs);
  transition: border-color 0.16s ease, box-shadow 0.16s ease;
}

.f-card:hover {
  border-color: #CBD5E1;
  box-shadow: var(--shadow-sm);
}

.f-icon-box {
  width: 44px;
  height: 44px;
  border-radius: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 12px;
}

.f-icon-blue { background-color: var(--primary-soft); }
.f-icon-purple { background-color: var(--purple-bg); }
.f-icon-teal { background-color: var(--teal-bg); }

.f-title {
  font-size: 16px !important;
  font-weight: 600 !important;
  color: var(--text-primary) !important;
  margin: 0 0 4px 0 !important;
}

.f-sub {
  font-size: 13px !important;
  font-weight: 400 !important;
  color: var(--text-secondary) !important;
  margin: 0 !important;
}

/* ------------------------------------------------------------------------- */
/* Right Document Panel Components                                           */
/* ------------------------------------------------------------------------- */
.doc-panel-title-row {
  display: flex;
  align-items: center;
  gap: 8px;
  height: 40px;
}

.doc-panel-heading {
  font-size: 20px !important;
  font-weight: 600 !important;
  color: var(--text-primary) !important;
  margin: 0 !important;
  padding: 0 !important;
  line-height: 1.2 !important;
  white-space: nowrap;
}

/* Filter Pills: All, PDF, TXT, MD (Streamlit stButtonGroup) */
div[data-testid="stButtonGroup"],
div[data-testid="stButtonGroup"] > div {
  display: flex !important;
  flex-wrap: wrap !important;
  gap: 6px !important;
  max-width: 100% !important;
  overflow: visible !important;
}

div[data-testid="stButtonGroup"] button {
  background-color: var(--card-bg) !important;
  border: 1px solid var(--border-main) !important;
  color: var(--text-secondary) !important;
  border-radius: 999px !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  padding: 4px 11px !important;
  min-height: 30px !important;
  height: 30px !important;
  white-space: nowrap !important;
}

div[data-testid="stButtonGroup"] button[aria-checked="true"],
div[data-testid="stButtonGroup"] button[aria-pressed="true"],
div[data-testid="stButtonGroup"] button[kind="pillsActive"],
div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-pillsActive"] {
  background-color: var(--primary-soft) !important;
  border-color: #BFDBFE !important;
  color: var(--primary) !important;
  font-weight: 600 !important;
}

/* Document Cards: #FFFFFF, #E2E8F0 border, 12px radius, 68px min-height, 14px padding */
.doc-item-card {
  background-color: var(--card-bg);
  border: 1px solid var(--border-main);
  border-radius: var(--radius-card);
  min-height: 68px;
  padding: 14px;
  margin-bottom: 8px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  box-shadow: var(--shadow-xs);
}

.doc-item-left {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
}

.doc-type-icon {
  width: 34px;
  height: 38px;
  border-radius: 8px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 10px;
  font-weight: 700;
  flex-shrink: 0;
}

.doc-type-pdf {
  background-color: var(--danger-bg);
  color: var(--danger);
  border: 1px solid #FECACA;
}

.doc-type-txt {
  background-color: var(--primary-soft);
  color: var(--primary);
  border: 1px solid #BFDBFE;
}

.doc-type-md {
  background-color: var(--teal-bg);
  color: var(--teal);
  border: 1px solid #99F6E4;
}

.doc-item-info {
  min-width: 0;
}

.doc-item-name {
  font-size: 14px;
  font-weight: 600;
  color: var(--text-primary);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  max-width: 175px;
}

.doc-item-meta {
  font-size: 13px;
  color: var(--text-secondary);
  margin-top: 2px;
}

.doc-status-ok {
  width: 24px;
  height: 24px;
  border-radius: 999px;
  background-color: var(--success-bg);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.doc-status-err {
  width: 24px;
  height: 24px;
  border-radius: 999px;
  background-color: var(--danger-bg);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.doc-empty-box {
  background-color: var(--card-bg);
  border: 1px dashed var(--border-input);
  border-radius: var(--radius-card);
  padding: 24px 16px;
  text-align: center;
  color: var(--text-secondary);
  font-size: 13px;
  line-height: 1.55;
  margin-top: 8px;
}

/* ------------------------------------------------------------------------- */
/* Primary & Secondary Buttons in Main Area                                  */
/* ------------------------------------------------------------------------- */
.stMain .stButton > button[kind="primary"],
.stMain .stButton > button[data-testid="stBaseButton-primary"],
.stMain [data-testid="stPopover"] > button[kind="primary"],
.stMain [data-testid="stPopover"] > button[data-testid="stBaseButton-primary"] {
  background-color: var(--primary) !important;
  border: 1px solid var(--primary) !important;
  color: #FFFFFF !important;
  border-radius: var(--radius-md) !important;
  min-height: 40px !important;
  padding: 0 20px !important;
  font-size: 14px !important;
  font-weight: 600 !important;
}

.stMain .stButton > button[kind="primary"]:hover,
.stMain .stButton > button[data-testid="stBaseButton-primary"]:hover,
.stMain [data-testid="stPopover"] > button[kind="primary"]:hover,
.stMain [data-testid="stPopover"] > button[data-testid="stBaseButton-primary"]:hover {
  background-color: var(--primary-hover) !important;
  border-color: var(--primary-hover) !important;
}

.stMain .stButton > button[kind="secondary"],
.stMain .stButton > button[data-testid="stBaseButton-secondary"],
.stMain .stDownloadButton > button,
.stMain [data-testid="stPopover"] > button {
  background-color: var(--card-bg) !important;
  border: 1px solid var(--border-main) !important;
  color: var(--text-primary) !important;
  border-radius: var(--radius-sm) !important;
  font-size: 13px !important;
  font-weight: 500 !important;
}

.stMain .stButton > button[kind="secondary"]:hover,
.stMain .stButton > button[data-testid="stBaseButton-secondary"]:hover,
.stMain .stDownloadButton > button:hover,
.stMain [data-testid="stPopover"] > button:hover {
  background-color: var(--header-bg) !important;
  border-color: var(--border-input) !important;
}

/* ------------------------------------------------------------------------- */
/* Conversation Interface & Chat Input Composer                              */
/* ------------------------------------------------------------------------- */
.stMain div[data-testid="stChatMessage"] {
  background-color: var(--card-bg);
  border: 1px solid var(--border-main);
  border-radius: var(--radius-card);
  padding: 16px 20px;
  margin-bottom: 12px;
  box-shadow: var(--shadow-xs);
}

.stMain div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background-color: #EEF2FF;
  border-color: #DBEAFE;
}

.stMain div[data-testid="stChatMessage"] p,
.stMain div[data-testid="stChatMessage"] li {
  color: var(--text-primary);
  font-size: 15px;
  line-height: 1.6;
}

.stMain div[data-testid="stChatMessage"] code {
  background-color: #F1F5F9;
  color: var(--primary);
  border: 1px solid var(--border-main);
  border-radius: 6px;
  padding: 2px 6px;
  font-size: 0.88em;
}

/* Composer: #FFFFFF, #CBD5E1 border, 16px radius, 60px min-height, 32px mx, 24px mb */
.stMain div[data-testid="stChatInput"] {
  background-color: var(--card-bg) !important;
  border: 1px solid var(--border-input) !important;
  border-radius: var(--radius-lg) !important;
  min-height: 60px !important;
  padding: 8px 12px !important;
  margin: 8px 16px 16px 16px !important;
  box-shadow: var(--shadow-composer) !important;
}

.stMain div[data-testid="stChatInput"]:focus-within {
  border-color: var(--primary) !important;
}

.stMain div[data-testid="stChatInput"] textarea {
  color: var(--text-primary) !important;
  font-size: 14px !important;
}

.stMain div[data-testid="stChatInput"] textarea::placeholder {
  color: var(--text-secondary) !important;
}

.stMain div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"] {
  background-color: var(--primary) !important;
  color: #FFFFFF !important;
  border-radius: 10px !important;
  width: 40px !important;
  height: 40px !important;
}

.stMain div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"]:hover {
  background-color: var(--primary-hover) !important;
}

/* Source Citation Cards (light theme) */
.src-card {
  padding: 12px 14px;
  margin: 8px 0;
  border-radius: var(--radius-sm);
  background-color: var(--workspace-bg);
  border: 1px solid var(--border-main);
  border-left: 3px solid var(--primary);
}

.src-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
}

.src-score {
  font-size: 12px;
  font-weight: 600;
  color: var(--primary);
  background-color: var(--primary-soft);
  padding: 2px 8px;
  border-radius: 999px;
  font-variant-numeric: tabular-nums;
}

.src-bar {
  height: 4px;
  border-radius: 4px;
  background-color: var(--border-main);
  margin: 8px 0;
  overflow: hidden;
}

.src-bar > i {
  display: block;
  height: 100%;
  background-color: var(--primary);
  border-radius: 4px;
}

.src-text {
  font-size: 13px;
  color: var(--text-secondary);
  line-height: 1.55;
}

.subpage-wrap {
  padding: 24px 32px;
}

/* ------------------------------------------------------------------------- */
/* Responsive Breakpoints (Tablet & Mobile)                                  */
/* ------------------------------------------------------------------------- */
@media (max-width: 1180px) {
  .doc-panel-heading {
    font-size: 17px !important;
  }
  div[data-testid="stHorizontalBlock"]:has(.doc-panel-anchor) > div[data-testid="stColumn"]:nth-child(2) {
    padding: 16px 14px !important;
  }
  .stMain [data-testid="stPopover"] > button[kind="primary"],
  .stMain [data-testid="stPopover"] > button[data-testid="stBaseButton-primary"] {
    padding: 0 10px !important;
    font-size: 13px !important;
  }
}

@media (max-width: 1024px) {
  div[data-testid="stHorizontalBlock"]:has(.doc-panel-anchor) > div[data-testid="stColumn"]:nth-child(1) {
    padding: 16px 20px !important;
  }
  .feature-cards-row {
    gap: 12px;
  }
}

@media (max-width: 768px) {
  .st-key-app_header_bar {
    padding: 12px 16px 12px 52px !important;
  }
  .header-title {
    font-size: 18px !important;
  }
  .feature-cards-row {
    grid-template-columns: 1fr;
    max-width: 360px;
  }
  .welcome-stage {
    min-height: auto;
    padding: 16px 8px 24px 8px;
  }
  .welcome-heading {
    font-size: 26px;
  }
  div[data-testid="stHorizontalBlock"]:has(.doc-panel-anchor) > div[data-testid="stColumn"]:nth-child(2) {
    border-left: none;
    border-top: 1px solid var(--border-main);
    min-height: auto;
  }
  .stMain div[data-testid="stChatInput"] {
    margin: 8px 0 12px 0 !important;
  }
}
</style>
"""

# --------------------------------------------------------------------------- #
# Custom SVG Icons & Illustrations (strictly matching reference image)
# --------------------------------------------------------------------------- #
SVG_ATLAS_LOGO = """
<svg width="32" height="32" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path d="M16 4L27 26H21.4L16 14.8L10.6 26H5L16 4Z" fill="#60A5FA"/>
  <path d="M16 4L27 26H21.4L16 14.8V4Z" fill="#2563EB"/>
  <path d="M11.6 21.5H20.4L18.8 18.2H13.2L11.6 21.5Z" fill="#93C5FD"/>
</svg>
"""

SVG_SIDEBAR_DOC = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
  <polyline points="14 2 14 8 20 8"/>
  <line x1="16" y1="13" x2="8" y2="13"/>
  <line x1="16" y1="17" x2="8" y2="17"/>
</svg>
"""

SVG_KEY_ICON = """
<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#94A3B8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <circle cx="7.5" cy="15.5" r="5.5"/>
  <path d="m21 2-9.6 9.6"/>
  <path d="m15.5 7.5 3 3L22 7l-3-3"/>
</svg>
"""

SVG_LAYERS_SIDEBAR = """
<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#94A3B8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <polygon points="12 2 2 7 12 12 22 7 12 2"/>
  <polyline points="2 17 12 22 22 17"/>
  <polyline points="2 12 12 17 22 12"/>
</svg>
"""

SVG_SLIDERS_ICON = """
<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#94A3B8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <line x1="4" y1="21" x2="4" y2="14"/>
  <line x1="4" y1="10" x2="4" y2="3"/>
  <line x1="12" y1="21" x2="12" y2="12"/>
  <line x1="12" y1="8" x2="12" y2="3"/>
  <line x1="20" y1="21" x2="20" y2="16"/>
  <line x1="20" y1="12" x2="20" y2="3"/>
  <line x1="1" y1="14" x2="7" y2="14"/>
  <line x1="9" y1="8" x2="15" y2="8"/>
  <line x1="17" y1="16" x2="23" y2="16"/>
</svg>
"""

SVG_WELCOME_ILLUSTRATION = """
<svg width="156" height="132" viewBox="0 0 156 132" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect x="26" y="24" width="106" height="84" rx="18" fill="#E0E7FF" fill-opacity="0.72"/>
  <rect x="20" y="34" width="96" height="72" rx="16" transform="rotate(-6 20 34)" fill="#DBEAFE" fill-opacity="0.85"/>
  <g transform="rotate(-5 78 66)">
    <path d="M44 20C44 15.5817 47.5817 12 52 12H88L110 34V104C110 108.418 106.418 112 102 112H52C47.5817 112 44 108.418 44 104V20Z" fill="#FFFFFF" stroke="#2563EB" stroke-width="2.5"/>
    <path d="M88 12V28C88 31.3137 90.6863 34 94 34H110" fill="#DBEAFE"/>
    <path d="M88 12V28C88 31.3137 90.6863 34 94 34H110" stroke="#2563EB" stroke-width="2.5" stroke-linejoin="round"/>
    <rect x="57" y="47" width="32" height="5.5" rx="2.75" fill="#93C5FD"/>
    <rect x="57" y="61" width="40" height="5.5" rx="2.75" fill="#60A5FA"/>
    <rect x="57" y="75" width="26" height="5.5" rx="2.75" fill="#93C5FD"/>
  </g>
</svg>
"""

SVG_UPLOAD_CARD = """
<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#1D4ED8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
  <polyline points="17 8 12 3 7 8"/>
  <line x1="12" y1="3" x2="12" y2="15"/>
</svg>
"""

SVG_CHAT_CARD = """
<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#7C3AED" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
</svg>
"""

SVG_LAYERS_CARD = """
<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <polygon points="12 2 2 7 12 12 22 7 12 2"/>
  <polyline points="2 17 12 22 22 17"/>
  <polyline points="2 12 12 17 22 12"/>
</svg>
"""

SVG_DOC_HEADER = """
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0F172A" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
  <polyline points="14 2 14 8 20 8"/>
  <line x1="16" y1="13" x2="8" y2="13"/>
  <line x1="16" y1="17" x2="8" y2="17"/>
</svg>
"""

SVG_CHECK_GREEN = """
<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#16A34A" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <polyline points="20 6 9 17 4 12"/>
</svg>
"""

SVG_ALERT_RED = """
<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#EF4444" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <circle cx="12" cy="12" r="10"/>
  <line x1="12" y1="8" x2="12" y2="12"/>
  <line x1="12" y1="16" x2="12.01" y2="16"/>
</svg>
"""

SVG_WAVES_WELCOME = """
<svg class="welcome-waves" viewBox="0 0 1200 180" preserveAspectRatio="none" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path d="M0 95C240 155 440 35 720 90C960 137 1100 72 1200 95V180H0V95Z" fill="#DBEAFE" fill-opacity="0.42"/>
  <path d="M0 128C280 72 520 158 840 112C1020 86 1130 118 1200 128V180H0V128Z" fill="#EDE9FE" fill-opacity="0.38"/>
</svg>
"""

SVG_WAVE_SIDEBAR = """
<svg class="sidebar-brand-wave" viewBox="0 0 260 44" preserveAspectRatio="none" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path d="M0 24C65 6 135 42 260 16V44H0V24Z" fill="#2563EB" fill-opacity="0.24"/>
</svg>
"""


# --------------------------------------------------------------------------- #
# RAG core (preserved)
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    source: str
    page: int | None
    text: str


def read_file(name: str, data: bytes) -> list[tuple[int | None, str]]:
    """Return a list of (page_number_or_None, text)."""
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, (p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    return [(None, data.decode("utf-8", errors="ignore"))]


def split_words(text: str, size: int, overlap: int) -> list[str]:
    words = re.sub(r"\s+", " ", text).strip().split(" ")
    if not words or words == [""]:
        return []
    step = max(size - overlap, 1)
    out = []
    for start in range(0, len(words), step):
        piece = words[start : start + size]
        if len(piece) >= 12 or start == 0:
            out.append(" ".join(piece))
        if start + size >= len(words):
            break
    return out


@st.cache_resource(show_spinner=False)
def build_index(signature: str, files: tuple, size: int, overlap: int):
    """files: tuple of (name, bytes). signature only keys the cache."""
    chunks: list[Chunk] = []
    doc_stats: dict[str, dict] = {}
    for name, data in files:
        try:
            pages = read_file(name, data)
            page_count = len(pages) if name.lower().endswith(".pdf") else None
            file_chunks = 0
            for page, text in pages:
                for piece in split_words(text, size, overlap):
                    chunks.append(Chunk(name, page, piece))
                    file_chunks += 1
            doc_stats[name] = {
                "pages": page_count,
                "chunks": file_chunks,
                "status": "indexed" if file_chunks > 0 else "empty",
                "error": None if file_chunks > 0 else "No extractable text found.",
            }
        except Exception as exc:
            doc_stats[name] = {
                "pages": None,
                "chunks": 0,
                "status": "error",
                "error": str(exc),
            }
    if not chunks:
        return {"chunks": [], "vec": None, "matrix": None, "doc_stats": doc_stats}
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, min_df=1)
    matrix = vec.fit_transform([c.text for c in chunks])
    return {"chunks": chunks, "vec": vec, "matrix": matrix, "doc_stats": doc_stats}


def retrieve(index, query: str, k: int, min_score: float):
    if not index or not index.get("vec") or index.get("matrix") is None:
        return []
    q = index["vec"].transform([query])
    sims = cosine_similarity(q, index["matrix"]).ravel()
    order = np.argsort(sims)[::-1][:k]
    return [(index["chunks"][i], float(sims[i])) for i in order if sims[i] >= min_score]


def build_messages(question, hits, history, strict, has_docs):
    if has_docs:
        context = "\n\n".join(
            f"[{n}] ({c.source}{f', page {c.page}' if c.page else ''})\n{c.text}"
            for n, (c, _) in enumerate(hits, 1)
        ) or "No relevant passages were found."
        rule = (
            "Answer only from the numbered context passages. If the context does not contain the answer, "
            "say that the documents do not cover it."
            if strict
            else "Prefer the numbered context passages. If you add general knowledge, say so clearly."
        )
        system = (
            "You are a precise document assistant. "
            + rule
            + " Cite supporting passages inline as [1], [2]. Be concise and well structured.\n\nContext:\n"
            + context
        )
    else:
        system = "You are a helpful, concise assistant. No documents are loaded, so answer from general knowledge."
    return [{"role": "system", "content": system}, *history, {"role": "user", "content": question}]


# --------------------------------------------------------------------------- #
# Groq helpers (preserved)
# --------------------------------------------------------------------------- #
def get_api_key() -> str:
    try:
        secret = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret = ""
    return secret or os.getenv("GROQ_API_KEY", "")


@st.cache_data(ttl=600, show_spinner=False)
def list_models(api_key: str) -> list[str]:
    client = Groq(api_key=api_key)
    ids = [
        m.id
        for m in client.models.list().data
        if getattr(m, "active", True) and not any(k in m.id.lower() for k in EXCLUDED_MODEL_KEYS)
    ]
    return sorted(ids)


def stream_answer(client, model, messages, temperature):
    stream = client.chat.completions.create(model=model, messages=messages, temperature=temperature, stream=True)
    for event in stream:
        if not event.choices:
            continue
        delta = event.choices[0].delta.content
        if delta:
            yield delta


# --------------------------------------------------------------------------- #
# Session & Document helpers
# --------------------------------------------------------------------------- #
def init_state():
    defaults = {
        "messages": [],
        "docs": [],
        "active_nav": "Chat",
        "show_docs_panel": True,
        "doc_filter": "All",
        "uploader_nonce": 0,
        "api_key_override": "",
        "top_k": 4,
        "min_score": 0.05,
        "strict": True,
        "chunk_size": 220,
        "chunk_overlap": 40,
        "memory_turns": 10,
        "pending_prompt": None,
        "regenerate_idx": None,
    }
    for key, val in defaults.items():
        st.session_state.setdefault(key, val)


def ingest_uploaded_files(uploaded_files) -> int:
    """Merge newly uploaded files into session_state.docs without duplicates."""
    if not uploaded_files:
        return 0
    existing = {(d["name"], d["hash"]) for d in st.session_state.docs}
    added = 0
    for f in uploaded_files:
        data = f.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        if (f.name, digest) in existing:
            continue
        ext = f.name.lower().rsplit(".", 1)[-1] if "." in f.name else "txt"
        st.session_state.docs.append(
            {
                "id": f"{f.name}-{digest[:10]}",
                "name": f.name,
                "ext": ext,
                "data": data,
                "size_kb": max(1, round(len(data) / 1024)),
                "hash": digest,
            }
        )
        existing.add((f.name, digest))
        added += 1
    return added


def remove_doc(doc_id: str):
    st.session_state.docs = [d for d in st.session_state.docs if d["id"] != doc_id]


def render_sources(hits):
    top = max((s for _, s in hits), default=1.0) or 1.0
    blocks = []
    for n, (chunk, score) in enumerate(hits, 1):
        label = html.escape(chunk.source) + (f", p. {chunk.page}" if chunk.page else "")
        preview = html.escape(chunk.text[:420]) + ("..." if len(chunk.text) > 420 else "")
        blocks.append(
            f'<div class="src-card"><div class="src-head"><span>[{n}] {label}</span>'
            f'<span class="src-score">{score:.2f}</span></div>'
            f'<div class="src-bar"><i style="width:{max(score / top, 0.04) * 100:.0f}%"></i></div>'
            f'<div class="src-text">{preview}</div></div>'
        )
    st.markdown("".join(blocks), unsafe_allow_html=True)


def export_markdown(messages) -> str:
    lines = ["# Conversation export", ""]
    for m in messages:
        lines.append(f"**{'You' if m['role'] == 'user' else 'Assistant'}**\n\n{m['content']}\n")
        for n, (c, s) in enumerate(m.get("sources", []), 1):
            lines.append(f"- Source {n}: {c.source}" + (f", page {c.page}" if c.page else "") + f" (score {s:.2f})")
        lines.append("")
    return "\n".join(lines)


def generate_reply(question: str, api_key: str, model_id: str, temperature: float, index, has_docs: bool):
    """Run retrieval and stream a response for a user prompt."""
    hits = retrieve(index, question, st.session_state.top_k, st.session_state.min_score) if has_docs else []
    recent = deque(
        ({"role": m["role"], "content": m["content"]} for m in st.session_state.messages),
        maxlen=st.session_state.memory_turns,
    )
    messages = build_messages(question, hits, list(recent), st.session_state.strict, has_docs=has_docs)

    with st.chat_message("assistant"):
        try:
            client = Groq(api_key=api_key)
            with st.spinner("Generating response..."):
                answer = st.write_stream(stream_answer(client, model_id, messages, temperature))
        except Exception as exc:
            st.error(f"The request failed: {exc}. Check your API key, model choice and rate limits, then try again.")
            st.stop()
        if hits:
            with st.expander(f"Sources ({len(hits)})"):
                render_sources(hits)
        elif has_docs:
            st.caption("No passages met the relevance threshold. Lower minimum relevance in Settings to widen retrieval.")
    return answer, hits


def render_document_panel(index, build_error: str | None, compact: bool = True):
    """Render the right-side (or full-page) Document Management Panel."""
    docs = st.session_state.docs
    doc_stats = index.get("doc_stats", {}) if index else {}

    if compact:
        st.markdown('<span class="doc-panel-anchor"></span>', unsafe_allow_html=True)

    head_left, head_right = st.columns([1.05, 1.1], vertical_alignment="center")
    with head_left:
        st.markdown(
            f'<div class="doc-panel-title-row">{SVG_DOC_HEADER}'
            f'<div class="doc-panel-heading">Documents</div></div>',
            unsafe_allow_html=True,
        )
    with head_right:
        with st.popover("Add", icon=":material/add:", type="primary", width="stretch"):
            st.caption("Upload PDF, TXT, or Markdown files")
            picked = st.file_uploader(
                "Upload documents",
                type=["pdf", "txt", "md"],
                accept_multiple_files=True,
                key=f"panel_uploader_{st.session_state.uploader_nonce}",
                label_visibility="collapsed",
            )
            if picked:
                added = ingest_uploaded_files(picked)
                if added:
                    st.session_state.uploader_nonce += 1
                    st.rerun()

    counts = {
        "All": len(docs),
        "PDF": sum(1 for d in docs if d["ext"] == "pdf"),
        "TXT": sum(1 for d in docs if d["ext"] == "txt"),
        "MD": sum(1 for d in docs if d["ext"] == "md"),
    }
    filter_options = ["All", "PDF", "TXT", "MD"]
    selected_filter = st.pills(
        "Filter documents",
        options=filter_options,
        default=st.session_state.doc_filter if st.session_state.doc_filter in filter_options else "All",
        format_func=lambda opt: f"{opt} ({counts[opt]})",
        label_visibility="collapsed",
        key="doc_filter_pills",
    )
    if selected_filter:
        st.session_state.doc_filter = selected_filter

    if build_error:
        st.error(build_error)

    active_filter = st.session_state.doc_filter
    visible_docs = docs if active_filter == "All" else [d for d in docs if d["ext"] == active_filter.lower()]

    if not docs:
        st.markdown(
            '<div class="doc-empty-box">No documents uploaded yet.<br>'
            "Click <strong>+ Add</strong> above or attach files in the message bar to upload PDF, TXT, or MD files.</div>",
            unsafe_allow_html=True,
        )
        return

    if not visible_docs:
        st.markdown(
            f'<div class="doc-empty-box">No {html.escape(active_filter)} files uploaded.</div>',
            unsafe_allow_html=True,
        )
        return

    for doc in visible_docs:
        info = doc_stats.get(doc["name"], {})
        status = info.get("status", "indexed" if index else "pending")
        pages = info.get("pages")
        chunks = info.get("chunks", 0)
        ext_upper = doc["ext"].upper()
        badge_cls = "doc-type-pdf" if doc["ext"] == "pdf" else ("doc-type-md" if doc["ext"] == "md" else "doc-type-txt")

        if status == "indexed":
            if pages is not None:
                meta = f"{pages} {'page' if pages == 1 else 'pages'} · Indexed"
            else:
                meta = f"{chunks} {'passage' if chunks == 1 else 'passages'} · Indexed"
            status_badge = f'<span class="doc-status-ok" title="Indexed">{SVG_CHECK_GREEN}</span>'
        elif status == "empty":
            meta = "No extractable text"
            status_badge = f'<span class="doc-status-err" title="Empty">{SVG_ALERT_RED}</span>'
        elif status == "error":
            meta = "Processing failed"
            status_badge = f'<span class="doc-status-err" title="Error">{SVG_ALERT_RED}</span>'
        else:
            meta = f"{doc['size_kb']} KB · Processing"
            status_badge = f'<span class="doc-status-ok" title="Processing">{SVG_CHECK_GREEN}</span>'

        c_card, c_menu = st.columns([6.5, 1], vertical_alignment="center")
        with c_card:
            st.markdown(
                f'<div class="doc-item-card">'
                f'<div class="doc-item-left">'
                f'<span class="doc-type-icon {badge_cls}">{html.escape(ext_upper)}</span>'
                f'<div class="doc-item-info">'
                f'<div class="doc-item-name" title="{html.escape(doc["name"])}">{html.escape(doc["name"])}</div>'
                f'<div class="doc-item-meta">{html.escape(meta)}</div>'
                f"</div></div>"
                f"{status_badge}"
                f"</div>",
                unsafe_allow_html=True,
            )
        with c_menu:
            with st.popover("", icon=":material/more_vert:", help="Document options"):
                st.markdown(f"**{doc['name']}**")
                st.caption(f"Type: {ext_upper} · Size: {doc['size_kb']} KB · Passages: {chunks}")
                if info.get("error"):
                    st.error(info["error"])
                if st.button("Remove", key=f"rm_{doc['id']}", icon=":material/delete:", width="stretch"):
                    remove_doc(doc["id"])
                    st.rerun()

    if not compact and docs:
        st.divider()
        if st.button("Clear all documents", icon=":material/delete_sweep:", type="secondary"):
            st.session_state.docs = []
            st.rerun()


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
init_state()

env_api_key = get_api_key()

with st.sidebar:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        f'<div class="sidebar-brand">{SVG_ATLAS_LOGO}<span class="atlas-wordmark">Atlas</span></div>',
        unsafe_allow_html=True,
    )

    for nav_name, nav_icon in NAV_ITEMS:
        is_active = st.session_state.active_nav == nav_name
        if st.button(
            nav_name,
            key=f"nav_{nav_name}",
            icon=nav_icon,
            type="primary" if is_active else "secondary",
            width="stretch",
        ):
            st.session_state.active_nav = nav_name
            st.rerun()

    st.markdown(
        '<div class="sidebar-divider"></div><div class="config-heading">Configuration</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="cfg-label"><span class="cfg-label-left">{SVG_KEY_ICON}<span>Groq API Key</span></span></div>',
        unsafe_allow_html=True,
    )
    entered_key = st.text_input(
        "Groq API Key",
        value=st.session_state.api_key_override,
        type="password",
        placeholder="Configured via environment" if env_api_key else "Enter gsk_...",
        label_visibility="collapsed",
    )
    st.session_state.api_key_override = entered_key
    api_key = entered_key.strip() or env_api_key

    models, model_error = [], None
    if api_key:
        try:
            models = list_models(api_key)
        except Exception as exc:
            model_error = str(exc)

    st.markdown(
        f'<div class="cfg-label"><span class="cfg-label-left">{SVG_LAYERS_SIDEBAR}<span>Model</span></span></div>',
        unsafe_allow_html=True,
    )
    if models:
        default_i = models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0
        model_id = st.selectbox("Model", models, index=default_i, label_visibility="collapsed")
    else:
        model_id = DEFAULT_MODEL
        st.selectbox("Model", [DEFAULT_MODEL], index=0, disabled=True, label_visibility="collapsed")
        if model_error:
            st.error(f"Could not load models: {model_error}")

    temp_label_slot = st.empty()
    temperature = st.slider(
        "Temperature",
        0.0,
        1.5,
        0.20,
        0.05,
        label_visibility="collapsed",
    )
    temp_label_slot.markdown(
        f'<div class="cfg-label"><span class="cfg-label-left">{SVG_SLIDERS_ICON}<span>Temperature</span></span>'
        f'<span class="cfg-temp-val">{temperature:.2f}</span></div>',
        unsafe_allow_html=True,
    )

    with st.expander("Advanced settings"):
        st.session_state.top_k = st.slider("Passages per question", 1, 10, st.session_state.top_k)
        st.session_state.min_score = st.slider("Minimum relevance", 0.0, 0.5, st.session_state.min_score, 0.01)
        st.session_state.strict = st.toggle("Answer only from documents", value=st.session_state.strict)
        st.session_state.chunk_size = st.slider("Chunk size (words)", 80, 500, st.session_state.chunk_size, 10)
        st.session_state.chunk_overlap = st.slider("Overlap (words)", 0, 150, st.session_state.chunk_overlap, 5)
        st.session_state.memory_turns = st.slider("Conversation memory", 2, 20, st.session_state.memory_turns, 2)

    st.markdown(
        f'<div class="sidebar-brand-card">'
        f'<div class="brand-card-top">'
        f'<span class="brand-card-icon">{SVG_SIDEBAR_DOC}</span>'
        f'<div><div class="brand-card-title">Atlas</div><div class="brand-card-sub">Document Q&amp;A</div></div>'
        f'</div>'
        f'<p class="brand-card-desc">Chat with your documents with grounded answers.</p>'
        f'{SVG_WAVE_SIDEBAR}'
        f'</div>',
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------- #
# Build Document Index
# --------------------------------------------------------------------------- #
index, build_error = None, None
if st.session_state.docs:
    files = tuple((d["name"], d["data"]) for d in st.session_state.docs)
    overlap = min(st.session_state.chunk_overlap, st.session_state.chunk_size - 10)
    sig = hashlib.sha256(
        b"".join(d for _, d in files) + str((st.session_state.chunk_size, overlap)).encode()
    ).hexdigest()
    try:
        with st.spinner("Indexing documents..."):
            index = build_index(sig, files, st.session_state.chunk_size, overlap)
        if index and not index.get("chunks"):
            build_error = "No readable text was found. Scanned PDFs require OCR before upload."
    except Exception as exc:
        build_error = f"Could not process files: {exc}"

has_docs = bool(index and index.get("chunks"))

# --------------------------------------------------------------------------- #
# Application Header (#F1F3FA, 72-80px height, spanning workspace + doc panel)
# --------------------------------------------------------------------------- #
nav = st.session_state.active_nav
header_titles = {
    "Chat": "Document Q&A",
    "Documents": "Documents",
    "History": "History",
    "Settings": "Settings",
}

with st.container(key="app_header_bar"):
    has_msgs = bool(st.session_state.messages)
    if has_msgs and nav == "Chat":
        h_left, h_right = st.columns([2.6, 1.8], vertical_alignment="center")
    else:
        h_left, h_right = st.columns([3.6, 1.0], vertical_alignment="center")

    with h_left:
        st.markdown(
            f'<div class="app-header-left">'
            f'<span class="header-accent-bar"></span>'
            f'<div class="header-title">{html.escape(header_titles[nav])}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with h_right:
        if has_msgs and nav == "Chat":
            ha1, ha2, ha3 = st.columns([1, 0.9, 1.25])
            with ha1:
                st.download_button(
                    "Export",
                    export_markdown(st.session_state.messages),
                    "conversation.md",
                    "text/markdown",
                    icon=":material/download:",
                    width="stretch",
                )
            with ha2:
                if st.button("Clear", icon=":material/delete:", width="stretch"):
                    st.session_state.messages = []
                    st.rerun()
            with ha3:
                toggle_txt = "Hide Docs" if st.session_state.show_docs_panel else f"Docs ({len(st.session_state.docs)})"
                if st.button(toggle_txt, icon=":material/dock_to_left:", width="stretch"):
                    st.session_state.show_docs_panel = not st.session_state.show_docs_panel
                    st.rerun()
        elif has_msgs:
            ha1, ha2 = st.columns(2)
            with ha1:
                st.download_button(
                    "Export",
                    export_markdown(st.session_state.messages),
                    "conversation.md",
                    "text/markdown",
                    icon=":material/download:",
                    width="stretch",
                )
            with ha2:
                if st.button("Clear", icon=":material/delete:", width="stretch"):
                    st.session_state.messages = []
                    st.rerun()
        elif nav == "Chat":
            toggle_txt = "Hide Docs" if st.session_state.show_docs_panel else f"Docs ({len(st.session_state.docs)})"
            if st.button(toggle_txt, icon=":material/dock_to_left:", width="stretch"):
                st.session_state.show_docs_panel = not st.session_state.show_docs_panel
                st.rerun()

# --------------------------------------------------------------------------- #
# Main Workspace Views
# --------------------------------------------------------------------------- #
if nav == "Chat":
    if st.session_state.show_docs_panel:
        col_main, col_docs = st.columns([55, 27], gap="small")
    else:
        col_main = st.container()
        col_docs = None

    with col_main:
        regen_idx = st.session_state.regenerate_idx
        if regen_idx is not None and 0 < regen_idx < len(st.session_state.messages):
            st.session_state.regenerate_idx = None
            user_prompt = st.session_state.messages[regen_idx - 1]["content"]
            st.session_state.messages = st.session_state.messages[: regen_idx - 1]
            st.session_state.pending_prompt = user_prompt

        if not st.session_state.messages and not st.session_state.pending_prompt:
            st.markdown(
                f'<div class="welcome-stage">'
                f'{SVG_WAVES_WELCOME}'
                f'<div class="welcome-content">'
                f'<div class="welcome-svg-wrap">{SVG_WELCOME_ILLUSTRATION}</div>'
                f'<div class="welcome-heading">Ask anything about <span>your documents</span></div>'
                f'<p class="welcome-sub">Upload your files, ask questions, and get accurate, cited answers instantly.</p>'
                f'<div class="feature-cards-row">'
                f'<div class="f-card">'
                f'<div class="f-icon-box f-icon-blue">{SVG_UPLOAD_CARD}</div>'
                f'<div class="f-title">Upload Documents</div>'
                f'<p class="f-sub">PDF, TXT, MD</p>'
                f'</div>'
                f'<div class="f-card">'
                f'<div class="f-icon-box f-icon-purple">{SVG_CHAT_CARD}</div>'
                f'<div class="f-title">Ask Questions</div>'
                f'<p class="f-sub">Get precise answers</p>'
                f'</div>'
                f'<div class="f-card">'
                f'<div class="f-icon-box f-icon-teal">{SVG_LAYERS_CARD}</div>'
                f'<div class="f-title">View Citations</div>'
                f'<p class="f-sub">Trace to source</p>'
                f'</div>'
                f'</div>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            chat_scroll = st.container(height=540, border=False, autoscroll=True)
            with chat_scroll:
                for idx, msg in enumerate(st.session_state.messages):
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])
                        if msg["role"] == "assistant":
                            if msg.get("sources"):
                                with st.expander(f"Sources ({len(msg['sources'])})"):
                                    render_sources(msg["sources"])
                            a_col1, a_col2, _ = st.columns([1.15, 1.4, 5])
                            with a_col1:
                                with st.popover("Copy", icon=":material/content_copy:"):
                                    st.code(msg["content"], language="markdown")
                            with a_col2:
                                if st.button(
                                    "Regenerate",
                                    key=f"regen_{idx}",
                                    icon=":material/refresh:",
                                ):
                                    st.session_state.regenerate_idx = idx
                                    st.rerun()

                if st.session_state.pending_prompt:
                    prompt_text = st.session_state.pending_prompt
                    st.session_state.pending_prompt = None
                    if not api_key:
                        st.error("Add your Groq API key in the sidebar to continue.")
                    else:
                        with st.chat_message("user"):
                            st.markdown(prompt_text)
                        answer, hits = generate_reply(prompt_text, api_key, model_id, temperature, index, has_docs)
                        st.session_state.messages.append({"role": "user", "content": prompt_text})
                        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": hits})
                        st.rerun()

        composer_val = st.chat_input(
            "Ask a question about your documents...",
            accept_file="multiple",
            file_type=["pdf", "txt", "md"],
            key="main_chat_input",
        )
        if composer_val:
            attached_files = getattr(composer_val, "files", None) or []
            prompt_text = (getattr(composer_val, "text", None) or "").strip()
            added_from_chat = ingest_uploaded_files(attached_files)

            if prompt_text:
                if not api_key:
                    st.error("Add your Groq API key in the sidebar to continue.")
                else:
                    st.session_state.pending_prompt = prompt_text
                    st.rerun()
            elif added_from_chat:
                st.rerun()

    if col_docs is not None:
        with col_docs:
            render_document_panel(index, build_error, compact=True)

elif nav == "Documents":
    st.markdown('<div class="subpage-wrap">', unsafe_allow_html=True)
    c_up, c_list = st.columns([1, 1.5], gap="large")
    with c_up:
        st.markdown("#### Upload Files")
        st.caption("Add PDF, TXT, or Markdown files to include in retrieval.")
        picked = st.file_uploader(
            "Drag and drop files",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            key=f"page_uploader_{st.session_state.uploader_nonce}",
        )
        if picked:
            added = ingest_uploaded_files(picked)
            if added:
                st.session_state.uploader_nonce += 1
                st.rerun()
        if has_docs:
            st.success(f"{len(index['chunks'])} passages indexed across {len(st.session_state.docs)} document(s).")
    with c_list:
        render_document_panel(index, build_error, compact=False)
    st.markdown("</div>", unsafe_allow_html=True)

elif nav == "History":
    st.markdown('<div class="subpage-wrap">', unsafe_allow_html=True)
    if not st.session_state.messages:
        st.info("No conversation history yet. Start a conversation in Chat.")
    else:
        query_filter = st.text_input("Search conversation", placeholder="Filter messages by keyword...")
        pairs = []
        msgs = st.session_state.messages
        for i in range(0, len(msgs), 2):
            u_msg = msgs[i]
            a_msg = msgs[i + 1] if i + 1 < len(msgs) else None
            if query_filter:
                q_low = query_filter.lower()
                in_u = q_low in u_msg["content"].lower()
                in_a = a_msg and q_low in a_msg["content"].lower()
                if not (in_u or in_a):
                    continue
            pairs.append((i // 2 + 1, u_msg, a_msg))

        if not pairs:
            st.caption("No turns match that keyword.")
        for turn_no, u_msg, a_msg in pairs:
            with st.expander(f"Turn {turn_no}: {u_msg['content'][:80]}", expanded=True):
                st.markdown(f"**You:** {u_msg['content']}")
                if a_msg:
                    st.markdown(f"**Atlas:** {a_msg['content']}")
                    if a_msg.get("sources"):
                        render_sources(a_msg["sources"])
    st.markdown("</div>", unsafe_allow_html=True)

elif nav == "Settings":
    st.markdown('<div class="subpage-wrap">', unsafe_allow_html=True)
    s1, s2 = st.columns(2, gap="large")
    with s1:
        st.markdown("#### Retrieval")
        st.session_state.top_k = st.slider("Passages per question", 1, 10, st.session_state.top_k, key="set_topk")
        st.session_state.min_score = st.slider(
            "Minimum relevance",
            0.0,
            0.5,
            st.session_state.min_score,
            0.01,
            key="set_minscore",
            help="Passages scoring below this cosine similarity threshold are ignored.",
        )
        st.session_state.strict = st.toggle(
            "Answer only from documents",
            value=st.session_state.strict,
            key="set_strict",
        )
    with s2:
        st.markdown("#### Chunking & Memory")
        st.session_state.chunk_size = st.slider("Chunk size (words)", 80, 500, st.session_state.chunk_size, 10, key="set_chunk")
        st.session_state.chunk_overlap = st.slider("Overlap (words)", 0, 150, st.session_state.chunk_overlap, 5, key="set_overlap")
        st.session_state.memory_turns = st.slider(
            "Conversation memory (messages)",
            2,
            20,
            st.session_state.memory_turns,
            2,
            key="set_mem",
        )
    st.markdown("</div>", unsafe_allow_html=True)
