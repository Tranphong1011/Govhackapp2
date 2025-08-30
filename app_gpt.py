# app_realtime_openai.py
# Real-time, grounded AI chatbot for multi-dataset analytics (NT Gov style)
# - Streamlit chat UI + OpenAI API streaming
# - Function-calling tools operate over uploaded DataFrames (NotebookLM-like grounding)
# - Scope-limited: assistant chỉ trả lời dựa trên dữ liệu đã upload qua tool-calls
# - Audit Trail: ghi lại mọi tool call (name, args, row_count, preview)
# ---------------------------------------------------------------

import os
import io
import json
import hashlib
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from dateutil.relativedelta import relativedelta
from dateutil import parser as dateparser

# ===== OpenAI SDK =====
# pip install -U openai
from openai import OpenAI
# client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

# --- thêm sau phần import ---
def get_openai_client_from_secrets_env_or_input():
    import os
    import streamlit as st


    # 1) Streamlit secrets
    key = None
    try:
        key = st.secrets.get("OPENAI_API_KEY", None)  # secrets.toml
    except Exception:
        pass

    # 2) Env var
    if not key:
        key = os.getenv("OPENAI_API_KEY")

    # 3) Fallback: nhập ở sidebar (ẩn ký tự)
    if not key:
        key = st.sidebar.text_input(
            "OpenAI API key",
            type="password",
            help="Ưu tiên lưu ở .streamlit/secrets.toml hoặc biến môi trường"
        )
        if key:
            st.session_state["_runtime_api_key"] = True  # đánh dấu là nhập runtime

    if not key:
        st.sidebar.error("Chưa có API key. Hãy đặt OPENAI_API_KEY (secrets hoặc biến môi trường).")
        return None

    # KHÔNG log key, KHÔNG ghi vào audit
    return OpenAI(api_key=key)


# ====== App constants ======
APP_TITLE = "NT Gov – Real-time Data Chatbot (OpenAI)"
DEFAULT_MODEL = "gpt-4o-mini"      # bạn có thể đổi thành "o4-mini" / "gpt-4.1-mini" tùy nhu cầu & quota
MAX_PREVIEW_ROWS = 200             # tránh trả quá nặng vào model
TZ_LABEL = "Australia/Adelaide"

# ====== Session bootstrap ======
def ensure_session():
    ss = st.session_state
    ss.setdefault("catalog", {})
    ss.setdefault("chat_messages", [])
    ss.setdefault("audit_log", [])
    ss.setdefault("model_name", DEFAULT_MODEL)
    ss.setdefault("show_audit", False)
    ss.setdefault("scaffolds", [])
    ss.setdefault("scaffold_signature", "")
    ss.setdefault("queued_question", None)   # <--- thêm dòng này


ensure_session()

# ====== Utils ======
def sha1_bytes(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()

def safe_read(uploaded_file) -> Tuple[pd.DataFrame, bytes]:
    name = uploaded_file.name.lower()
    raw = uploaded_file.read()
    bio = io.BytesIO(raw)
    if name.endswith(".csv"):
        df = pd.read_csv(bio)
    elif name.endswith(".xlsx") or name.endswith(".xls"):
        df = pd.read_excel(bio)
    elif name.endswith(".json"):
        df = pd.read_json(bio, lines=False)
    elif name.endswith(".parquet"):
        df = pd.read_parquet(bio)
    else:
        raise ValueError("Unsupported file type. Use CSV, Excel, JSON, or Parquet.")
    # normalize columns
    df.columns = [str(c).strip() for c in df.columns]
    return df, raw

def try_parse_datetime(sr: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(sr):
        return sr
    try:
        return pd.to_datetime(sr, errors="coerce", infer_datetime_format=True)
    except Exception:
        return sr

def cast_dates_inplace(df: pd.DataFrame) -> None:
    for c in df.columns:
        s = df[c]
        if s.dtype == object:
            # heuristic: try parse when many look like date
            nonnull = s.dropna().astype(str)
            if nonnull.empty:
                continue
            sample = nonnull.sample(min(20, len(nonnull)), random_state=0).tolist()
            hits = 0
            for v in sample:
                try:
                    _ = dateparser.parse(v)
                    hits += 1
                except Exception:
                    pass
            if hits >= max(3, len(sample)//3):
                df[c] = try_parse_datetime(s)

def profile_df(df: pd.DataFrame) -> Dict[str, Any]:
    prof = {
        "shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "nulls": {c: int(df[c].isna().sum()) for c in df.columns},
        "datetime_ranges": {}
    }
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            nonnull = df[c].dropna()
            if not nonnull.empty:
                prof["datetime_ranges"][c] = {
                    "min": str(nonnull.min()),
                    "max": str(nonnull.max())
                }
    return prof

# ====== Data Tools (to be called by the model) ======
# Mọi tool đều chỉ dùng dữ liệu trong session_state["catalog"].

def list_tables_tool() -> Dict[str, Any]:
    cat = st.session_state["catalog"]
    tables = []
    for name, meta in cat.items():
        df = meta["df"]
        tables.append({
            "name": name,
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
        })
    return {"tables": tables}

def get_schema_tool(table: str) -> Dict[str, Any]:
    cat = st.session_state["catalog"]
    if table not in cat:
        return {"error": f"Table '{table}' not found."}
    df = cat[table]["df"]
    return {
        "table": table,
        "columns": [{"name": c, "dtype": str(df[c].dtype)} for c in df.columns]
    }

def head_tool(table: str, n: int = 10) -> Dict[str, Any]:
    cat = st.session_state["catalog"]
    if table not in cat:
        return {"error": f"Table '{table}' not found."}
    df = cat[table]["df"].head(min(n, MAX_PREVIEW_ROWS))
    return {"table": table, "rows": df.to_dict(orient="records")}

def describe_tool(table: str, columns: Optional[List[str]] = None) -> Dict[str, Any]:
    cat = st.session_state["catalog"]
    if table not in cat:
        return {"error": f"Table '{table}' not found."}
    df = cat[table]["df"]
    cols = columns or [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    desc = df[cols].describe(include="all").to_dict()
    return {"table": table, "describe": desc}

def _apply_filters(df: pd.DataFrame, filters: Optional[List[Dict[str, Any]]]) -> Tuple[pd.DataFrame, List[str]]:
    """filters: list of {column, op, value}, op in ==,!=,>,<,>=,<=,in (value list)"""
    where_notes = []
    if not filters:
        return df, where_notes
    d = df.copy()
    for f in filters:
        col = f.get("column")
        op = f.get("op")
        val = f.get("value")
        if col not in d.columns:
            continue
        sr = d[col]
        note = f"{col} {op} {val}"
        try:
            if op == "==":
                d = d[sr == val]
            elif op == "!=":
                d = d[sr != val]
            elif op == ">":
                d = d[sr > val]
            elif op == "<":
                d = d[sr < val]
            elif op == ">=":
                d = d[sr >= val]
            elif op == "<=":
                d = d[sr <= val]
            elif op == "in" and isinstance(val, list):
                d = d[sr.isin(val)]
            else:
                note += " (ignored: bad op/value)"
        except Exception:
            note += " (ignored: type mismatch)"
        where_notes.append(note)
    return d, where_notes

def aggregate_tool(
    table: str,
    group_by: Optional[List[str]] = None,
    metrics: Optional[List[Dict[str, str]]] = None,
    filters: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """
    metrics: list of {"column": "amount", "operation": "sum|mean|count|min|max|median|std"}
    """
    cat = st.session_state["catalog"]
    if table not in cat:
        return {"error": f"Table '{table}' not found."}
    df = cat[table]["df"]
    d, notes = _apply_filters(df, filters)

    if not metrics:
        return {"error": "metrics required."}

    agg_map = {}
    for m in metrics:
        col = m.get("column")
        op = (m.get("operation") or "").lower()
        if col not in d.columns:
            continue
        if op not in ["sum", "mean", "count", "min", "max", "median", "std"]:
            continue
        if op == "count":
            agg_map[col] = "count"
        else:
            agg_map[col] = op

    if not agg_map:
        return {"error": "no valid metrics."}

    if group_by:
        for g in group_by:
            if g not in d.columns:
                return {"error": f"group_by column '{g}' not in table."}
        res = d.groupby(group_by).agg(agg_map).reset_index()
    else:
        res = d.agg(agg_map).to_frame().T

    # truncate
    preview = res.head(min(len(res), MAX_PREVIEW_ROWS))
    return {
        "table": table,
        "group_by": group_by or [],
        "filters_applied": notes,
        "rows": preview.to_dict(orient="records"),
        "row_count": int(res.shape[0])
    }

def time_series_tool(
    table: str,
    date_col: str,
    value_col: str,
    freq: str = "M",
    filters: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """Aggregate value by period (freq: 'D','W','M','Q','Y')."""
    cat = st.session_state["catalog"]
    if table not in cat:
        return {"error": f"Table '{table}' not found."}
    df = cat[table]["df"].copy()
    if date_col not in df.columns or value_col not in df.columns:
        return {"error": "date_col or value_col not found."}
    df[date_col] = try_parse_datetime(df[date_col])

    d, notes = _apply_filters(df, filters)
    d = d.dropna(subset=[date_col])
    d["period"] = d[date_col].dt.to_period(freq).dt.to_timestamp()
    res = d.groupby("period")[value_col].sum().reset_index()
    res = res.sort_values("period")
    preview = res.head(min(len(res), MAX_PREVIEW_ROWS))
    return {
        "table": table,
        "date_col": date_col,
        "value_col": value_col,
        "freq": freq,
        "filters_applied": notes,
        "rows": preview.to_dict(orient="records"),
        "row_count": int(res.shape[0])
    }

def vendor_outliers_tool(
    table: str,
    vendor_col: str,
    amount_col: str,
    method: str = "zscore",
    top_k: int = 20
) -> Dict[str, Any]:
    cat = st.session_state["catalog"]
    if table not in cat:
        return {"error": f"Table '{table}' not found."}
    df = cat[table]["df"].copy()
    if vendor_col not in df.columns or amount_col not in df.columns:
        return {"error": "vendor_col or amount_col not found."}

    grp = df.groupby(vendor_col, dropna=True)[amount_col].agg(["count", "sum", "mean", "std"]).reset_index()
    if method == "zscore":
        grp["zscore"] = (grp["mean"] - grp["mean"].mean()) / (grp["mean"].std(ddof=0) + 1e-9)
        res = grp.sort_values("zscore", ascending=False).head(top_k)
    else:
        q1 = grp["mean"].quantile(0.25)
        q3 = grp["mean"].quantile(0.75)
        iqr = q3 - q1 + 1e-9
        res = grp.assign(iqr_flag=(grp["mean"] > (q3 + 1.5 * iqr))).sort_values("mean", ascending=False).head(top_k)

    return {
        "table": table,
        "rows": res.to_dict(orient="records"),
        "row_count": int(res.shape[0])
    }

# ====== Tool registry (name -> (callable, json schema)) ======
TOOL_SPECS = {
    "list_tables": {
        "callable": lambda **kwargs: list_tables_tool(),
        "schema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False
        },
        "description": "List available tables with row/col counts."
    },
    "get_schema": {
        "callable": lambda table: get_schema_tool(table),
        "schema": {
            "type": "object",
            "properties": {"table": {"type": "string"}},
            "required": ["table"],
            "additionalProperties": False
        },
        "description": "Get column names and dtypes for a table."
    },
    "head": {
        "callable": lambda table, n=10: head_tool(table, n),
        "schema": {
            "type": "object",
            "properties": {
                "table": {"type": "string"},
                "n": {"type": "integer", "minimum": 1, "maximum": MAX_PREVIEW_ROWS}
            },
            "required": ["table"],
            "additionalProperties": False
        },
        "description": "Preview first n rows of a table (truncated)."
    },
    "describe": {
        "callable": lambda table, columns=None: describe_tool(table, columns),
        "schema": {
            "type": "object",
            "properties": {
                "table": {"type": "string"},
                "columns": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["table"],
            "additionalProperties": False
        },
        "description": "Describe numeric columns or selected columns."
    },
    "aggregate": {
        "callable": lambda table, group_by=None, metrics=None, filters=None: aggregate_tool(table, group_by, metrics, filters),
        "schema": {
            "type": "object",
            "properties": {
                "table": {"type": "string"},
                "group_by": {"type": "array", "items": {"type": "string"}},
                "metrics": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "column": {"type": "string"},
                            "operation": {"type": "string", "enum": ["sum", "mean", "count", "min", "max", "median", "std"]}
                        },
                        "required": ["column", "operation"],
                        "additionalProperties": False
                    }
                },
                "filters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "column": {"type": "string"},
                            "op": {"type": "string", "enum": ["==", "!=", ">", "<", ">=", "<=", "in"]},
                            "value": {}
                        },
                        "required": ["column", "op", "value"],
                        "additionalProperties": False
                    }
                }
            },
            "required": ["table", "metrics"],
            "additionalProperties": False
        },
        "description": "Group-by aggregations with safe filters."
    },
    "time_series": {
        "callable": lambda table, date_col, value_col, freq="M", filters=None: time_series_tool(table, date_col, value_col, freq, filters),
        "schema": {
            "type": "object",
            "properties": {
                "table": {"type": "string"},
                "date_col": {"type": "string"},
                "value_col": {"type": "string"},
                "freq": {"type": "string", "enum": ["D", "W", "M", "Q", "Y"]},
                "filters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "column": {"type": "string"},
                            "op": {"type": "string", "enum": ["==", "!=", ">", "<", ">=", "<=", "in"]},
                            "value": {}
                        },
                        "required": ["column", "op", "value"],
                        "additionalProperties": False
                    }
                }
            },
            "required": ["table", "date_col", "value_col"],
            "additionalProperties": False
        },
        "description": "Aggregate a numeric column by period."
    },
    "vendor_outliers": {
        "callable": lambda table, vendor_col, amount_col, method="zscore", top_k=20: vendor_outliers_tool(table, vendor_col, amount_col, method, top_k),
        "schema": {
            "type": "object",
            "properties": {
                "table": {"type": "string"},
                "vendor_col": {"type": "string"},
                "amount_col": {"type": "string"},
                "method": {"type": "string", "enum": ["zscore", "iqr"]},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 200}
            },
            "required": ["table", "vendor_col", "amount_col"],
            "additionalProperties": False
        },
        "description": "Find vendor-level spend outliers."
    }
}

def tool_list_for_openai() -> List[Dict[str, Any]]:
    """Convert TOOL_SPECS to OpenAI 'tools' format for Chat Completions API."""
    tools = []
    for name, spec in TOOL_SPECS.items():
        tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": spec["description"],
                "parameters": spec["schema"]
            }
        })
    return tools

def run_tool_locally(tool_name: str, tool_args: Dict[str, Any]) -> Dict[str, Any]:
    """Run tool and append to Audit Trail (with preview)."""
    if tool_name not in TOOL_SPECS:
        return {"error": f"Unknown tool '{tool_name}'"}
    try:
        result = TOOL_SPECS[tool_name]["callable"](**(tool_args or {}))
    except Exception as e:
        result = {"error": f"Tool '{tool_name}' failed: {e}"}

    # optional preview (first few rows if available)
    preview = None
    if isinstance(result, dict) and isinstance(result.get("rows"), list):
        preview = result["rows"][:5]  # show first 5 rows

    st.session_state["audit_log"].append({
        "ts": str(datetime.now()),
        "tool": tool_name,
        "args": tool_args,
        "result_meta": {
            "table": result.get("table"),
            "keys": list(result.keys()),
            "row_count": (result.get("row_count") if isinstance(result.get("row_count"), int) else None)
        },
        "preview": preview
    })
    return result
# ===== Trust Score =====
DATE_LIKE_KEYS = ("date", "day", "month", "year", "period", "week", "quarter", "fy", "fiscal")

def _columns_exist(df: pd.DataFrame, cols: List[str]) -> Tuple[int, int]:
    if not cols: 
        return (0, 0)
    ok = sum(1 for c in cols if c in df.columns)
    return (ok, len(cols))

def _collect_used_tables_and_cols(entry: Dict[str, Any]) -> Tuple[Optional[str], List[str]]:
    """Heuristic: lấy table + các cột được tham chiếu trong args theo từng tool."""
    args = entry.get("args", {}) or {}
    tool = entry.get("tool")

    table = args.get("table") or entry.get("result_meta", {}).get("table")
    cols = []

    if tool == "aggregate":
        # metrics columns
        for m in (args.get("metrics") or []):
            if isinstance(m, dict) and "column" in m:
                cols.append(m["column"])
        # group_by
        for g in (args.get("group_by") or []):
            cols.append(g)
        # filters
        for f in (args.get("filters") or []):
            if isinstance(f, dict) and "column" in f:
                cols.append(f["column"])

    elif tool == "time_series":
        for k in ("date_col", "value_col"):
            v = args.get(k)
            if isinstance(v, str):
                cols.append(v)

    elif tool == "describe":
        for c in (args.get("columns") or []):
            cols.append(c)

    # get_schema, head, list_tables, vendor_outliers...
    if tool == "vendor_outliers":
        for k in ("vendor_col", "amount_col"):
            v = args.get(k)
            if isinstance(v, str):
                cols.append(v)

    # dedupe
    cols = [c for c in dict.fromkeys(cols)]
    return table, cols

def compute_trust_score_for_turn(audit_slice: List[Dict[str, Any]], catalog: Dict[str, Dict[str, Any]], question: str) -> Dict[str, Any]:
    """
    Trả về: {"score": int, "components": {...}, "tables_used": [...], "errors": [...]}.
    Thành phần & trọng số (tổng 100):
      - Grounding vào bảng/cột thật: 30
      - Đủ dữ liệu/không rỗng:      25
      - Thực thi không lỗi:         15
      - Rõ ràng thời gian:          10
      - Phạm vi/độ phức tạp:        10
      - Độ đầy đủ audit (bước):     10
    """
    if not audit_slice:
        return {"score": 0, "components": {"grounding":0,"data":0,"no_errors":0,"time":0,"scope":0,"audit":0}, "tables_used": [], "errors":["no_tool_calls"]}

    tables_used = []
    errors = []
    total_col_checks = 0
    total_col_ok = 0
    nonzero_sets = 0
    sets_considered = 0
    has_time_signal = False
    tools_ok = True

    # 1) Grounding: bảng/cột tồn tại
    for e in audit_slice:
        tool = e.get("tool")
        if tool == "__turn_summary__":
            continue
        table, cols = _collect_used_tables_and_cols(e)
        if table:
            tables_used.append(table)
            meta = catalog.get(table)
            if meta is None:
                errors.append(f"table_not_found:{table}")
                tools_ok = False
                continue
            df = meta["df"]
            ok, tot = _columns_exist(df, cols)
            total_col_ok += ok
            total_col_checks += tot

        # 2) Data sufficiency
        rc = e.get("result_meta", {}).get("row_count")
        if rc is not None:
            sets_considered += 1
            if isinstance(rc, int) and rc > 0:
                nonzero_sets += 1
        elif e.get("preview") is not None:
            sets_considered += 1
            if isinstance(e["preview"], list) and len(e["preview"]) > 0:
                nonzero_sets += 1

        # 3) Time clarity: dùng time_series hoặc filter theo cột dạng thời gian
        if tool == "time_series":
            has_time_signal = True
        if tool in ("aggregate", "time_series"):
            args = e.get("args", {}) or {}
            for f in (args.get("filters") or []):
                col = (f.get("column") or "").lower()
                if any(k in col for k in DATE_LIKE_KEYS):
                    has_time_signal = True

        # 4) Lỗi thực thi
        keys = (e.get("result_meta", {}).get("keys") or [])
        if "error" in keys:
            errors.append(f"tool_error:{tool}")
            tools_ok = False

    # Grounding score
    grounding = 30
    if total_col_checks > 0:
        grounding = int(round(30 * (total_col_ok / total_col_checks)))
    # Data sufficiency
    data_suf = 25 if (sets_considered > 0 and nonzero_sets > 0) else 5
    if sets_considered > 0:
        ratio = nonzero_sets / sets_considered
        data_suf = int(round(25 * ratio))
    # No errors
    no_errors = 15 if tools_ok else 0
    # Time clarity
    time_sc = 10 if has_time_signal else 4
    # Scope complexity (nhiều bảng quá -> trừ điểm)
    unique_tables = list(dict.fromkeys(tables_used))
    t = len(unique_tables)
    if t <= 1:
        scope = 10
    elif t == 2:
        scope = 8
    elif t == 3:
        scope = 6
    else:
        scope = 4
    # Audit completeness: có ít nhất 2 bước (ví dụ get_schema + aggregate/time_series)
    audit_comp = 10 if len([e for e in audit_slice if e.get("tool") != "__turn_summary__"]) >= 2 else 6

    score = grounding + data_suf + no_errors + time_sc + scope + audit_comp
    score = max(0, min(100, int(score)))
    return {
        "score": score,
        "components": {
            "grounding": grounding,
            "data": data_suf,
            "no_errors": no_errors,
            "time": time_sc,
            "scope": scope,
            "audit": audit_comp
        },
        "tables_used": unique_tables,
        "errors": errors
    }

def render_trust_badge(trust: Dict[str, Any]):
    score = trust.get("score", 0)
    # màu theo ngưỡng
    if score >= 85:
        color = "#17a34a"   # xanh
        label = "High"
    elif score >= 60:
        color = "#f59e0b"   # vàng
        label = "Medium"
    else:
        color = "#dc2626"   # đỏ
        label = "Low"
    bar = f"""
    <div style="border:1px solid #e5e7eb;border-radius:10px;padding:10px;margin:4px 0;">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong>Trust score</strong>
        <span style="font-weight:600;color:{color}">{score}/100 · {label}</span>
      </div>
      <div style="height:8px;background:#e5e7eb;border-radius:6px;margin-top:8px;">
        <div style="height:8px;width:{score}%;background:{color};border-radius:6px;"></div>
      </div>
    </div>
    """
    st.markdown(bar, unsafe_allow_html=True)

def compute_catalog_signature(catalog: Dict[str, Dict[str, Any]]) -> str:
    parts = []
    for name, meta in sorted(catalog.items()):
        df = meta["df"]
        cols = tuple(sorted(map(str, df.columns)))
        parts.append((name, int(df.shape[0]), int(df.shape[1]), cols))
    return hashlib.sha1(json.dumps(parts).encode("utf-8")).hexdigest()

def summarize_catalog(catalog: Dict[str, Dict[str, Any]], limit_cols: int = 12) -> List[Dict[str, Any]]:
    summary = []
    for name, meta in catalog.items():
        df = meta["df"]
        numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        datetime_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        categorical = [c for c in df.columns if c not in numeric + datetime_cols]
        summary.append({
            "table": name,
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
            "numeric": numeric[:limit_cols],
            "datetime": datetime_cols[:limit_cols],
            "categorical": categorical[:limit_cols],
        })
    return summary

def heuristic_scaffolds(catalog: Dict[str, Dict[str, Any]], k: int = 5) -> List[str]:
    qs = []
    for name, meta in catalog.items():
        cols = list(meta["df"].columns)
        low = [c.lower() for c in cols]
        def has(subs): return any(any(s in c for s in subs) for c in low)

        # Finance-like
        if has(["amount","payment","value","cost","price","spent","actual"]):
            if has(["date","month","year","period","txn","transaction"]):
                qs.append(f"Show spend trend by month in table {name}.")
            if has(["vendor","supplier","payee","contractor"]):
                qs.append(f"Show vendor payment outliers in table {name}.")
            if has(["budget","forecast","allocated","approved"]):
                qs.append(f"Am I going to meet my budget this year in table {name}?")

        # HR-like
        if has(["employee","staff","person","name"]) and has(["leave","absence","days","hours","days_taken"]):
            qs.append(f"What's the leave trend by month in table {name}?")
            qs.append(f"Which employees have the highest total leave in table {name}?")

        # Generic
        qs.append(f"List the columns and row count of table {name}.")
        qs.append(f"Show summary statistics for numeric columns in table {name}.")

    # dedupe + cắt còn k
    out = []
    for q in qs:
        if q not in out:
            out.append(q)
        if len(out) >= k:
            break
    return out

def generate_scaffolds_with_model(client: OpenAI, model: str, catalog: Dict[str, Dict[str, Any]], k: int = 5) -> List[str]:
    summary = summarize_catalog(catalog)
    sys = (
        "You propose concise, useful questions that can be answered ONLY with the provided tables via tools. "
        f"Return JSON: {{\"questions\": [.. up to {k} ..]}}. No IDs that may not exist; prefer trends, outliers, top-N, comparisons. "
        "Keep <= 100 chars per question."
    )
    usr = json.dumps({"tables": summary}, ensure_ascii=False)
    try:
        comp = client.chat.completions.create(
            model=model,
            messages=[{"role":"system","content":sys},{"role":"user","content":usr}],
            temperature=0.2,
        )
        content = (comp.choices[0].message.content or "").strip()
        data = None
        try:
            data = json.loads(content)
        except Exception:
            if "{" in content and "}" in content:
                s = content.find("{"); e = content.rfind("}")
                data = json.loads(content[s:e+1])
        if isinstance(data, dict) and isinstance(data.get("questions"), list):
            qs = [str(x).strip() for x in data["questions"] if str(x).strip()]
            # dedupe + limit
            out, seen = [], set()
            for q in qs:
                if q not in seen:
                    out.append(q); seen.add(q)
                if len(out) >= k:
                    break
            if out: return out
    except Exception:
        pass
    return heuristic_scaffolds(catalog, k=k)

def maybe_update_scaffolds():
    catalog = st.session_state["catalog"]
    if not catalog:
        st.session_state["scaffolds"] = []
        st.session_state["scaffold_signature"] = ""
        return
    sig = compute_catalog_signature(catalog)
    if sig != st.session_state.get("scaffold_signature"):
        client = get_openai_client_from_secrets_env_or_input()
        model = st.session_state.get("model_name", DEFAULT_MODEL)
        if client:
            qs = generate_scaffolds_with_model(client, model, catalog, k=5)
        else:
            qs = heuristic_scaffolds(catalog, k=5)
        st.session_state["scaffolds"] = qs
        st.session_state["scaffold_signature"] = sig

def process_question(q: str):
    st.session_state["chat_messages"].append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in st.session_state["chat_messages"]:
        messages.append({"role": m["role"], "content": m["content"]})

    client = get_openai_client_from_secrets_env_or_input()
    if client is None:
        with st.chat_message("assistant"):
            st.error("OPENAI_API_KEY chưa được cung cấp (secrets/env/UI).")
        st.stop()

    # === bắt đầu đo audit slice của lượt này
    _audit_before = len(st.session_state["audit_log"])

    final_text = stream_chat_with_tools(client, st.session_state["model_name"], messages)

    # === lấy audit slice & tính Trust Score
    audit_slice = st.session_state["audit_log"][_audit_before:]
    trust = compute_trust_score_for_turn(audit_slice, st.session_state["catalog"], q)

    # (tuỳ chọn) ghi tóm tắt lượt vào audit
    st.session_state["audit_log"].append({
        "ts": str(datetime.now()),
        "tool": "__turn_summary__",
        "args": {"question": q},
        "result_meta": {"trust_score": trust["score"], "components": trust["components"], "tables_used": trust["tables_used"]},
        "preview": None
    })

    # Lưu message assistant vào lịch sử (để rerender lần sau)
    if final_text and final_text.strip():
        st.session_state["chat_messages"].append({"role": "assistant", "content": final_text})

    # Hiển thị Trust Score ngay dưới câu trả lời đang stream xong
    render_trust_badge(trust)

# ====== OpenAI chat loop with streaming + function calling ======
def stream_chat_with_tools(client, model: str, messages: list, max_rounds: int = 4):
    tools = tool_list_for_openai()

    # 1 bong bóng duy nhất cho cả phiên
    assistant_cm = st.chat_message("assistant")
    assistant_md = assistant_cm.empty()

    for _ in range(max_rounds):
        # ---- Gọi model (cho phép tools) & stream token ----
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            stream=True,
            temperature=0.2,
        )

        streamed_text = ""
        tool_buf = {}              # idx -> {id,name,arguments(JSON string)}
        last_tool_delta = []

        for chunk in resp:
            choice = chunk.choices[0]
            delta = choice.delta

            # Nếu model stream chữ, cập nhật vào bong bóng này
            if delta and delta.content:
                streamed_text += delta.content
                assistant_md.markdown(streamed_text)

            # Gom tool_calls (thường tới cuối)
            if delta and delta.tool_calls:
                last_tool_delta = delta.tool_calls
                for tc in delta.tool_calls:
                    rec = tool_buf.get(tc.index, {"id": None, "name": None, "arguments": ""})
                    if tc.function:
                        if tc.function.name:
                            rec["name"] = tc.function.name
                        if tc.function.arguments:
                            rec["arguments"] += tc.function.arguments   # GIỮ DẠNG CHUỖI JSON
                    tool_buf[tc.index] = rec

        # Gắn id cho từng tool_call (nếu SDK trả ở chunk cuối)
        for tc in last_tool_delta or []:
            if tc.index in tool_buf and getattr(tc, "id", None):
                tool_buf[tc.index]["id"] = tc.id

        # Có tool_calls? => KHÔNG dùng streamed_text ở vòng này để tránh lặp
        if tool_buf:
            # Nếu vòng này chưa stream chữ nào, hiển thị trạng thái cho đẹp
            if not streamed_text:
                assistant_md.markdown("🛠️ Đang phân tích và gọi hàm trên dữ liệu của bạn…")

            tool_calls_payload = []
            for idx in sorted(tool_buf.keys()):
                call = tool_buf[idx]
                if not call.get("name"):
                    continue
                tool_calls_payload.append({
                    "id": call.get("id") or f"toolcall_{idx}",
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": call["arguments"] or "{}",
                    },
                })

            # (RẤT QUAN TRỌNG) Append assistant message có tool_calls, content = ""
            messages.append({
                "role": "assistant",
                "content": "",                 # << bỏ text preview để khỏi bị lặp
                "tool_calls": tool_calls_payload,
            })

            # Chạy tool & append tool-messages
            for call in tool_calls_payload:
                name = call["function"]["name"]
                args_json = call["function"]["arguments"] or "{}"
                try:
                    args = json.loads(args_json)
                except Exception:
                    args = {}
                out = run_tool_locally(name, args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": name,
                    "content": json.dumps(out),
                })

            # Lặp lại để lấy câu trả lời cuối sau khi đã có tool outputs
            continue

        # KHÔNG có tool_calls => streamed_text là câu trả lời cuối
        final_text = streamed_text.strip()
        return final_text

    # Phòng khi vượt quá max_rounds (hiếm)
    return "I couldn’t complete the request within the allowed tool-calling rounds."

# ====== System prompt ======
SYSTEM_PROMPT = f"""
You are an accuracy-first government data assistant for the Northern Territory.
STRICT RULES:
- Only answer using data from the user's uploaded tables by calling the provided tools (function calling).
- If data or required columns are missing, say so and ask the user to upload/map the needed fields.
- Prefer summaries, totals, trends, and clear caveats. Do NOT speculate or invent values.
- Keep answers concise; show metrics and, if applicable, guidance for follow-up queries.
- When showing time series, aggregate by period in the tool; do not compute numbers in your head.
- Always reference which table/columns you used in plain English in your final answer body.
Timezone label: {TZ_LABEL}.
"""

# ====== UI ======
st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title(APP_TITLE)
st.caption(f"Realtime OpenAI streaming • Grounded function-calling over multiple uploaded datasets • Timezone: {TZ_LABEL}")

with st.sidebar:
    st.header("📥 Upload datasets")
    files = st.file_uploader(
        "Upload multiple files (CSV, Excel, JSON, Parquet)",
        type=["csv", "xlsx", "xls", "json", "parquet"],
        accept_multiple_files=True
    )
    if files:
        for f in files:
            try:
                df, raw = safe_read(f)
                cast_dates_inplace(df)
                name = os.path.splitext(f.name)[0]
                st.session_state["catalog"][name] = {
                    "df": df,
                    "profile": profile_df(df),
                    "sha1": sha1_bytes(raw),
                    "filename": f.name
                }
                st.success(f"Loaded: {f.name} → table '{name}' ({df.shape[0]} rows, {df.shape[1]} cols)")
            except Exception as e:
                st.error(f"Failed to load {f.name}: {e}")
        maybe_update_scaffolds()

    st.divider()
    st.header("⚙️ Model")
    st.session_state["model_name"] = st.selectbox(
        "Choose model",
        options=["gpt-4o-mini", "gpt-4.1-mini", "o4-mini"],
        index=["gpt-4o-mini", "gpt-4.1-mini", "o4-mini"].index(DEFAULT_MODEL)
    )
    st.caption("Tip: o4-mini = reasoning; gpt-4o-mini = fast & cheaper.")

    st.divider()
    st.header("📤 Audit Trail")

    # nút bật/tắt panel
    if not st.session_state["show_audit"]:
        if st.button("👁️ View Audit Trail"):
            st.session_state["show_audit"] = True
    else:
        if st.button("🙈 Hide Audit Trail"):
            st.session_state["show_audit"] = False

    # download toàn bộ
    if st.session_state["audit_log"]:
        out = json.dumps(st.session_state["audit_log"], indent=2, default=str, ensure_ascii=False)
        st.download_button("⬇️ Download Audit (JSON)", out, file_name="audit_log.json", mime="application/json")

    # clear
    if st.session_state["audit_log"]:
        if st.button("🧹 Clear Audit Trail"):
            st.session_state["audit_log"].clear()
            st.success("Audit Trail cleared.")


    st.divider()
    st.header("🧭 Scaffolding")
    # Hiển thị 5 gợi ý hiện có (nếu chưa có, sẽ trống cho tới khi upload)
    scaffolds = st.session_state.get("scaffolds", [])
    if not scaffolds:
        st.caption("Upload dữ liệu để nhận gợi ý câu hỏi phù hợp.")
    else:
        st.caption("Gợi ý dựa trên schema dữ liệu bạn đã upload.")
        for i, q in enumerate(scaffolds):
            if st.button(f"💡 {q}", key=f"scaf_{i}"):
                st.session_state["queued_question"] = q   # chỉ xếp hàng
                st.rerun()                                # rerun để xử lý ở khu vực chính  

# Show catalog (schemas)
if st.session_state["catalog"]:
    maybe_update_scaffolds()
    with st.expander("🔎 Data catalog & profiles"):
        for name, meta in st.session_state["catalog"].items():
            df = meta["df"]
            st.markdown(f"**{name}** — {df.shape[0]} rows × {df.shape[1]} cols • *{meta['filename']}*")
            st.dataframe(df.head(12), use_container_width=True)
            st.json(meta["profile"])
def show_audit_trail():
    logs = st.session_state.get("audit_log", [])
    if not logs:
        st.info("No audit entries yet.")
        return

    # bảng tổng quan
    rows = []
    for i, e in enumerate(logs):
        rows.append({
            "#": i,
            "time": e.get("ts"),
            "tool": e.get("tool"),
            "table": (e.get("args", {}) or {}).get("table", e.get("result_meta", {}).get("table")),
            "row_count": e.get("result_meta", {}).get("row_count"),
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, height=min(420, 60 + 32*len(df)))

    # chọn 1 entry để soi
    idx = st.selectbox(
        "Inspect entry",
        options=list(range(len(logs))),
        index=len(logs)-1,
        format_func=lambda i: f"{i} • {logs[i]['tool']} • {logs[i]['ts']}"
    )
    entry = logs[int(idx)]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Arguments**")
        st.json(entry.get("args", {}))
    with c2:
        st.markdown("**Result meta**")
        st.json(entry.get("result_meta", {}))

    if entry.get("preview"):
        st.markdown("**Preview (first rows returned by tool)**")
        try:
            st.dataframe(pd.DataFrame(entry["preview"]), use_container_width=True)
        except Exception:
            st.json(entry["preview"])

    # export 1 entry
    st.download_button(
        "Download this entry (JSON)",
        data=json.dumps(entry, indent=2, ensure_ascii=False),
        file_name=f"audit_entry_{idx}.json",
        mime="application/json"
    )

if st.session_state.get("show_audit"):
    st.subheader("🔍 Audit Trail")
    show_audit_trail()
    st.divider()

st.divider()
st.subheader("💬 Chat (grounded & streamed)")

# Render past messages
for m in st.session_state["chat_messages"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
# === XỬ LÝ CÂU HỎI TỪ SIDEBAR ĐÃ XẾP HÀNG (THÊM Ở ĐÂY) ===
queued_q = st.session_state.get("queued_question")
if queued_q:
    st.session_state["queued_question"] = None   # reset để tránh chạy lặp
    process_question(queued_q)                   # hỏi & trả lời ở MAIN

# Chat input
user_msg = st.chat_input("Ask your data… (e.g., 'Spend trend by month in FY2024-25')")
if user_msg:
    process_question(user_msg)


st.divider()
st.caption("© 2025 — NT GovHack demo. This chatbot is strictly grounded in your uploads via function-calling tools.")
