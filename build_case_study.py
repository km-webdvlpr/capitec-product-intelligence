from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
NOTEBOOK_DIR = ROOT / "notebooks"
OUTPUT_DIR = ROOT / "outputs"
DOCS_DIR = ROOT / "docs"
DOCS_ASSETS_DIR = DOCS_DIR / "assets"
RNG = np.random.default_rng(17)

DATE_START = pd.Timestamp("2026-01-01 00:00:00")
DATE_END = pd.Timestamp("2026-03-31 23:59:00")
MONTH_STARTS = [
    pd.Timestamp("2026-01-01 00:00:00"),
    pd.Timestamp("2026-02-01 00:00:00"),
    pd.Timestamp("2026-03-01 00:00:00"),
]
MONTH_LABELS = [month.strftime("%Y-%m") for month in MONTH_STARTS]
PRODUCTS = ["core_banking", "savings", "credit", "insurance", "value_services", "connect"]

SEGMENT_CONFIG = {
    "entry_level": {
        "prob": 0.24,
        "income_range": (3200, 9500),
        "tenure_range": (2, 20),
        "salary_prob": 0.24,
        "login_lambda": 4.2,
        "txn_lambda": 6.0,
        "active_prob": 0.61,
        "failure_rate": 0.020,
        "branch_dependence": 0.58,
        "failure_sensitivity": 0.66,
        "start_products": {
            "savings": 0.07,
            "credit": 0.05,
            "insurance": 0.04,
            "value_services": 0.19,
            "connect": 0.07,
        },
    },
    "salary_core": {
        "prob": 0.32,
        "income_range": (8500, 23000),
        "tenure_range": (8, 72),
        "salary_prob": 0.87,
        "login_lambda": 8.6,
        "txn_lambda": 11.0,
        "active_prob": 0.77,
        "failure_rate": 0.017,
        "branch_dependence": 0.35,
        "failure_sensitivity": 0.43,
        "start_products": {
            "savings": 0.23,
            "credit": 0.15,
            "insurance": 0.13,
            "value_services": 0.38,
            "connect": 0.11,
        },
    },
    "digital_active": {
        "prob": 0.25,
        "income_range": (7000, 26000),
        "tenure_range": (6, 84),
        "salary_prob": 0.56,
        "login_lambda": 14.0,
        "txn_lambda": 15.0,
        "active_prob": 0.86,
        "failure_rate": 0.014,
        "branch_dependence": 0.21,
        "failure_sensitivity": 0.32,
        "start_products": {
            "savings": 0.27,
            "credit": 0.14,
            "insurance": 0.10,
            "value_services": 0.54,
            "connect": 0.23,
        },
    },
    "ecosystem_plus": {
        "prob": 0.12,
        "income_range": (12000, 42000),
        "tenure_range": (18, 120),
        "salary_prob": 0.81,
        "login_lambda": 19.0,
        "txn_lambda": 20.0,
        "active_prob": 0.92,
        "failure_rate": 0.012,
        "branch_dependence": 0.16,
        "failure_sensitivity": 0.24,
        "start_products": {
            "savings": 0.56,
            "credit": 0.28,
            "insurance": 0.33,
            "value_services": 0.66,
            "connect": 0.39,
        },
    },
    "risk_exposed": {
        "prob": 0.07,
        "income_range": (4500, 18000),
        "tenure_range": (4, 54),
        "salary_prob": 0.43,
        "login_lambda": 7.4,
        "txn_lambda": 10.0,
        "active_prob": 0.64,
        "failure_rate": 0.047,
        "branch_dependence": 0.46,
        "failure_sensitivity": 0.79,
        "start_products": {
            "savings": 0.08,
            "credit": 0.35,
            "insurance": 0.11,
            "value_services": 0.28,
            "connect": 0.05,
        },
    },
}

PROVINCES = {
    "Gauteng": 0.37,
    "Western Cape": 0.16,
    "KwaZulu-Natal": 0.17,
    "Eastern Cape": 0.08,
    "Free State": 0.05,
    "Limpopo": 0.05,
    "Mpumalanga": 0.04,
    "North West": 0.04,
    "Northern Cape": 0.04,
}

AGE_BANDS = {
    "18-24": 0.17,
    "25-34": 0.33,
    "35-44": 0.26,
    "45-54": 0.16,
    "55+": 0.08,
}


def ensure_dirs() -> None:
    for path in [DATA_DIR, NOTEBOOK_DIR, OUTPUT_DIR, DOCS_DIR, DOCS_ASSETS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def clip_prob(value: float, lower: float = 0.01, upper: float = 0.98) -> float:
    return float(np.clip(value, lower, upper))


def choice_from_prob_map(prob_map: dict[str, float]) -> str:
    keys = list(prob_map.keys())
    probs = np.array(list(prob_map.values()), dtype=float)
    probs = probs / probs.sum()
    return str(RNG.choice(keys, p=probs))


def maybe_adoption_date(signup_date: pd.Timestamp, adopted_flag: bool) -> pd.Timestamp | pd.NaT:
    if not adopted_flag:
        return pd.NaT
    days_active = max(25, int((DATE_START - signup_date).days) - 8)
    return signup_date + pd.Timedelta(days=int(RNG.integers(12, days_active)))


def month_random_timestamp(month_start: pd.Timestamp) -> pd.Timestamp:
    month_end = month_start + pd.offsets.MonthEnd(0)
    minutes = int((month_end + pd.Timedelta(days=1) - month_start).total_seconds() // 60)
    return month_start + pd.Timedelta(minutes=int(RNG.integers(0, minutes - 1)))


def generate_users(n_users: int = 15000) -> pd.DataFrame:
    segment_probs = {segment: config["prob"] for segment, config in SEGMENT_CONFIG.items()}
    rows: list[dict[str, object]] = []

    for idx in range(1, n_users + 1):
        segment = choice_from_prob_map(segment_probs)
        config = SEGMENT_CONFIG[segment]
        monthly_income = float(RNG.integers(config["income_range"][0], config["income_range"][1]))
        tenure_months = int(RNG.integers(config["tenure_range"][0], config["tenure_range"][1]))
        signup_date = DATE_START - pd.Timedelta(days=int(tenure_months * RNG.uniform(24, 32)))
        province = choice_from_prob_map(PROVINCES)
        age_band = choice_from_prob_map(AGE_BANDS)
        salary_bank_flag = bool(RNG.random() < config["salary_prob"])
        app_registered_flag = bool(
            RNG.random()
            < np.select([[segment == "entry_level"], [segment == "risk_exposed"]], [0.94, 0.92], default=0.99)
        )
        biometrics_enabled = bool(
            RNG.random()
            < np.select(
                [[segment == "entry_level"], [segment == "risk_exposed"]],
                [0.48, 0.55],
                default=0.83,
            )
        )
        network_risk = float(
            clip_prob(
                0.22
                + (0.08 if province in {"Eastern Cape", "Limpopo", "North West"} else 0.0)
                + (0.05 if segment == "risk_exposed" else 0.0),
                lower=0.08,
                upper=0.62,
            )
        )
        branch_dependence = float(
            clip_prob(config["branch_dependence"] + RNG.normal(0.0, 0.08), lower=0.05, upper=0.88)
        )
        failure_sensitivity = float(
            clip_prob(config["failure_sensitivity"] + RNG.normal(0.0, 0.09), lower=0.08, upper=0.95)
        )
        start_flags = {
            product: bool(RNG.random() < base_prob)
            for product, base_prob in config["start_products"].items()
        }
        if not app_registered_flag:
            start_flags["connect"] = False
        if monthly_income < 6000 and RNG.random() < 0.55:
            start_flags["insurance"] = False
        if tenure_months < 7 and RNG.random() < 0.65:
            start_flags["credit"] = False

        row = {
            "user_id": f"CP{idx:06d}",
            "generated_segment": segment,
            "province": province,
            "age_band": age_band,
            "monthly_income_zar": round(monthly_income, 2),
            "tenure_months": tenure_months,
            "signup_date": signup_date.date(),
            "salary_bank_flag": salary_bank_flag,
            "app_registered_flag": app_registered_flag,
            "biometrics_enabled": biometrics_enabled,
            "network_risk": round(network_risk, 4),
            "branch_dependence": round(branch_dependence, 4),
            "failure_sensitivity": round(failure_sensitivity, 4),
            "initial_tx_balance_zar": round(monthly_income * RNG.uniform(0.22, 0.78), 2),
            "initial_savings_balance_zar": round(monthly_income * RNG.uniform(0.2, 1.4), 2) if start_flags["savings"] else 0.0,
            "initial_credit_outstanding_zar": round(monthly_income * RNG.uniform(0.18, 0.62), 2) if start_flags["credit"] else 0.0,
            "core_banking_adopted_at": signup_date.date(),
        }
        for product in ["savings", "credit", "insurance", "value_services", "connect"]:
            row[f"start_{product}_flag"] = start_flags[product]
            adopted_at = maybe_adoption_date(signup_date, start_flags[product])
            row[f"{product}_adopted_at"] = adopted_at.date() if pd.notna(adopted_at) else pd.NaT
        rows.append(row)

    return pd.DataFrame(rows)


def monthly_product_adoption_probability(
    product: str,
    user_row: pd.Series,
    active_flag: bool,
    product_depth: int,
    successful_logins: int,
    transaction_count: int,
) -> float:
    if not active_flag:
        return 0.0

    base = {
        "savings": 0.012,
        "credit": 0.007,
        "insurance": 0.006,
        "value_services": 0.022,
        "connect": 0.010,
    }[product]
    segment = str(user_row["generated_segment"])
    salary_bank_flag = bool(user_row["salary_bank_flag"])
    income = float(user_row["monthly_income_zar"])
    age_band = str(user_row["age_band"])

    if product == "savings":
        base += 0.032 if salary_bank_flag else 0.0
        base += 0.012 if income >= 14000 else 0.0
        base += 0.010 if transaction_count >= 10 else 0.0
        base += 0.008 if segment in {"digital_active", "ecosystem_plus"} else 0.0
    elif product == "credit":
        base += 0.024 if segment == "risk_exposed" else 0.0
        base += 0.010 if segment == "salary_core" else 0.0
        base += 0.008 if income >= 12000 else -0.004
        base += 0.006 if product_depth >= 2 else 0.0
    elif product == "insurance":
        base += 0.020 if salary_bank_flag else 0.0
        base += 0.014 if product_depth >= 3 else 0.0
        base += 0.010 if segment == "ecosystem_plus" else 0.0
    elif product == "value_services":
        base += 0.020 if successful_logins >= 6 else 0.0
        base += 0.015 if transaction_count >= 12 else 0.0
        base += 0.018 if segment in {"digital_active", "ecosystem_plus"} else 0.0
    elif product == "connect":
        base += 0.026 if segment in {"digital_active", "ecosystem_plus"} else 0.0
        base += 0.014 if age_band in {"18-24", "25-34"} else 0.0
        base += 0.010 if successful_logins >= 8 else 0.0

    return clip_prob(base, lower=0.0, upper=0.22)


def derive_analytical_segment(row: pd.Series) -> str:
    if row["failure_exposure"] == "repeat" and not row["retained_30d"]:
        return "Friction-exposed at-risk"
    if row["retained_90d"] and row["product_depth_90d"] >= 4 and row["successful_logins_90d"] >= 30:
        return "Multi-product loyalists"
    if row["retained_60d"] and row["successful_logins_90d"] >= 22:
        return "Digital regulars"
    if row["primary_banked_90d"]:
        return "Transacting core"
    return "Light-touch basics"


def simulate_user_months(users: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    monthly_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for row in users.itertuples(index=False):
        segment = str(row.generated_segment)
        config = SEGMENT_CONFIG[segment]
        user_series = users.loc[users["user_id"].eq(row.user_id)].iloc[0]
        adopted = {"core_banking": True}
        adopted_at = {"core_banking": pd.Timestamp(row.core_banking_adopted_at)}
        for product in ["savings", "credit", "insurance", "value_services", "connect"]:
            adopted[product] = bool(getattr(row, f"start_{product}_flag"))
            product_date = getattr(row, f"{product}_adopted_at")
            adopted_at[product] = pd.Timestamp(product_date) if pd.notna(product_date) else pd.NaT

        prev_active = True
        prev_failed_tx = 0
        prev_failed_logins = 0
        prev_support_contacts = 0
        active_flags: list[bool] = []
        primary_banked_flags: list[bool] = []
        login_success_history: list[int] = []
        login_failure_history: list[int] = []
        failed_tx_history: list[int] = []
        support_history: list[int] = []
        transaction_history: list[int] = []

        for month_start in MONTH_STARTS:
            product_depth = int(sum(adopted.values()))
            active_prob = (
                config["active_prob"]
                - 0.045
                + (0.03 if row.salary_bank_flag else 0.0)
                + (0.012 * max(product_depth - 1, 0))
                - (0.18 * min(prev_failed_tx, 4) / 4)
                - (0.07 * min(prev_failed_logins, 3) / 3)
                - (0.05 * min(prev_support_contacts, 2) / 2)
                - (0.07 * float(row.failure_sensitivity))
                - (0.06 if not prev_active else 0.0)
                - (0.04 if prev_failed_tx >= 2 else 0.0)
                + (0.02 if month_start.month == 1 else 0.0)
            )
            active_flag = RNG.random() < clip_prob(active_prob, lower=0.09, upper=0.99)

            login_lambda = config["login_lambda"] * (1 + 0.08 * max(product_depth - 1, 0))
            login_lambda *= 0.92 if not bool(row.app_registered_flag) else 1.0
            login_attempts = int(RNG.poisson(max(0.4, login_lambda if active_flag else 0.55)))
            if active_flag and login_attempts == 0:
                login_attempts = 1

            login_failure_prob = clip_prob(
                0.028
                + (0.020 * float(row.network_risk))
                + (0.018 if not bool(row.biometrics_enabled) else 0.0)
                + (0.014 * float(row.branch_dependence)),
                lower=0.01,
                upper=0.18,
            )
            failed_logins = int(RNG.binomial(login_attempts, login_failure_prob)) if login_attempts else 0
            successful_logins = login_attempts - failed_logins

            txn_lambda = config["txn_lambda"] * (1 + (0.10 if row.salary_bank_flag else 0.0) + 0.05 * max(product_depth - 1, 0))
            transaction_count = int(RNG.poisson(max(0.35, txn_lambda if active_flag else 0.6)))
            if active_flag and transaction_count < 2:
                transaction_count = 2

            salary_inflow_flag = bool(row.salary_bank_flag and (active_flag or RNG.random() < 0.18) and RNG.random() < 0.89)
            primary_banked_flag = bool(salary_inflow_flag or (active_flag and successful_logins >= 3 and transaction_count >= 10))

            for product in ["savings", "credit", "insurance", "value_services", "connect"]:
                if adopted[product]:
                    continue
                adopt_prob = monthly_product_adoption_probability(
                    product=product,
                    user_row=user_series,
                    active_flag=active_flag,
                    product_depth=product_depth,
                    successful_logins=successful_logins,
                    transaction_count=transaction_count,
                )
                if RNG.random() < adopt_prob:
                    adopted[product] = True
                    adopted_at[product] = month_start + pd.Timedelta(days=int(RNG.integers(2, 24)))

            product_depth = int(sum(adopted.values()))
            failure_rate = (
                config["failure_rate"]
                + (0.010 * float(row.network_risk))
                + (0.012 if prev_failed_tx >= 3 else 0.0)
                + (0.016 if segment == "risk_exposed" else 0.0)
                - (0.003 if product_depth >= 4 else 0.0)
            )
            failed_transactions = int(RNG.binomial(transaction_count, clip_prob(failure_rate, lower=0.004, upper=0.14))) if transaction_count else 0
            support_contacts = int(
                min(
                    4,
                    RNG.poisson(
                        0.03
                        + (0.16 * failed_transactions)
                        + (0.05 * failed_logins)
                        + (0.05 if segment == "risk_exposed" else 0.0)
                    ),
                )
            )

            monthly_rows.append(
                {
                    "user_id": row.user_id,
                    "generated_segment": segment,
                    "month": month_start.strftime("%Y-%m"),
                    "month_start": month_start,
                    "active_flag": active_flag,
                    "login_attempts": login_attempts,
                    "successful_logins": successful_logins,
                    "failed_logins": failed_logins,
                    "transaction_count": transaction_count,
                    "failed_transactions": failed_transactions,
                    "support_contacts": support_contacts,
                    "salary_inflow_flag": salary_inflow_flag,
                    "primary_banked_flag": primary_banked_flag,
                    "product_depth": product_depth,
                    "core_banking_adopted": True,
                    "savings_adopted": adopted["savings"],
                    "credit_adopted": adopted["credit"],
                    "insurance_adopted": adopted["insurance"],
                    "value_services_adopted": adopted["value_services"],
                    "connect_adopted": adopted["connect"],
                    "branch_dependence": float(row.branch_dependence),
                    "biometrics_enabled": bool(row.biometrics_enabled),
                    "salary_bank_flag": bool(row.salary_bank_flag),
                }
            )

            active_flags.append(active_flag)
            primary_banked_flags.append(primary_banked_flag)
            login_success_history.append(successful_logins)
            login_failure_history.append(failed_logins)
            failed_tx_history.append(failed_transactions)
            support_history.append(support_contacts)
            transaction_history.append(transaction_count)
            prev_active = active_flag
            prev_failed_tx = failed_transactions
            prev_failed_logins = failed_logins
            prev_support_contacts = support_contacts

        total_failed_tx = int(sum(failed_tx_history))
        total_support_contacts = int(sum(support_history))
        total_transactions = int(sum(transaction_history))
        failure_rate_90d = total_failed_tx / max(total_transactions, 1)
        repeat_failure_months = int(sum(1 for value in failed_tx_history if value >= 2))
        if total_failed_tx == 0:
            failure_exposure = "none"
        elif total_failed_tx == 1 and failure_rate_90d < 0.08 and total_support_contacts <= 1:
            failure_exposure = "single"
        elif repeat_failure_months >= 1 or failure_rate_90d >= 0.1 or total_support_contacts >= 2:
            failure_exposure = "repeat"
        else:
            failure_exposure = "single"

        summary_rows.append(
            {
                "user_id": row.user_id,
                "successful_logins_90d": int(sum(login_success_history)),
                "failed_logins_90d": int(sum(login_failure_history)),
                "failed_transactions_90d": total_failed_tx,
                "support_contacts_90d": total_support_contacts,
                "digital_active_90d": bool(sum(login_success_history) >= 12 and sum(active_flags) >= 2),
                "primary_banked_90d": bool(sum(primary_banked_flags) >= 2),
                "retained_30d": bool(active_flags[-1]),
                "retained_60d": bool(active_flags[-2] and active_flags[-1]),
                "retained_90d": bool(all(active_flags)),
                "product_depth_90d": int(sum(adopted.values())),
                "failure_exposure": failure_exposure,
                "savings_adopted": adopted["savings"],
                "credit_adopted": adopted["credit"],
                "insurance_adopted": adopted["insurance"],
                "value_services_adopted": adopted["value_services"],
                "connect_adopted": adopted["connect"],
                "core_banking_adopted_at": adopted_at["core_banking"].date(),
                "savings_adopted_at": adopted_at["savings"].date() if pd.notna(adopted_at["savings"]) else pd.NaT,
                "credit_adopted_at": adopted_at["credit"].date() if pd.notna(adopted_at["credit"]) else pd.NaT,
                "insurance_adopted_at": adopted_at["insurance"].date() if pd.notna(adopted_at["insurance"]) else pd.NaT,
                "value_services_adopted_at": adopted_at["value_services"].date() if pd.notna(adopted_at["value_services"]) else pd.NaT,
                "connect_adopted_at": adopted_at["connect"].date() if pd.notna(adopted_at["connect"]) else pd.NaT,
            }
        )

    monthly_state = pd.DataFrame(monthly_rows)
    user_summary = pd.DataFrame(summary_rows)
    adoption_date_columns = [
        "core_banking_adopted_at",
        "savings_adopted_at",
        "credit_adopted_at",
        "insurance_adopted_at",
        "value_services_adopted_at",
        "connect_adopted_at",
    ]
    users_base = users.drop(columns=adoption_date_columns, errors="ignore")
    users_final = users_base.merge(user_summary, on="user_id", how="left")
    users_final["analytical_segment"] = users_final.apply(derive_analytical_segment, axis=1)
    return users_final, monthly_state


def login_failure_reason(segment: str) -> str:
    if segment == "risk_exposed":
        options = {"otp_timeout": 0.31, "network_timeout": 0.27, "auth_mismatch": 0.18, "outdated_app": 0.24}
    else:
        options = {"otp_timeout": 0.26, "network_timeout": 0.33, "auth_mismatch": 0.22, "outdated_app": 0.19}
    return choice_from_prob_map(options)


def generate_logins(monthly_state: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    counter = 1

    for row in monthly_state.itertuples(index=False):
        attempts = int(row.login_attempts)
        if attempts == 0:
            continue

        success_flags = np.array([True] * int(row.successful_logins) + [False] * int(row.failed_logins))
        RNG.shuffle(success_flags)

        for success_flag in success_flags:
            channel_weights = {"mobile_app": 0.84, "web_profile": 0.08, "branch_assist": 0.08}
            if row.branch_dependence > 0.5:
                channel_weights["branch_assist"] += 0.10
                channel_weights["mobile_app"] -= 0.08
            channel = choice_from_prob_map(channel_weights)
            rows.append(
                {
                    "login_id": f"LOG{counter:07d}",
                    "user_id": row.user_id,
                    "login_at": month_random_timestamp(pd.Timestamp(row.month_start)),
                    "month": row.month,
                    "channel": channel,
                    "success_flag": bool(success_flag),
                    "failure_reason": "" if success_flag else login_failure_reason(str(row.generated_segment)),
                    "biometrics_used": bool(row.biometrics_enabled and success_flag and RNG.random() < 0.78),
                    "session_minutes": round(float(RNG.uniform(1.8, 11.5)), 1) if success_flag else 0.3,
                }
            )
            counter += 1

    return pd.DataFrame(rows).sort_values("login_at").reset_index(drop=True)


def transaction_amount(transaction_type: str, monthly_income: float) -> float:
    if transaction_type == "salary_inflow":
        return round(float(monthly_income * RNG.uniform(0.86, 1.08)), 2)
    if transaction_type == "card_purchase":
        return round(float(RNG.gamma(2.3, 135.0)), 2)
    if transaction_type == "eft_transfer":
        return round(float(RNG.gamma(2.0, 230.0)), 2)
    if transaction_type == "cash_withdrawal":
        return round(float(RNG.gamma(2.2, 110.0)), 2)
    if transaction_type == "bill_pay":
        return round(float(RNG.gamma(1.9, 160.0)), 2)
    if transaction_type == "debit_order":
        return round(float(RNG.gamma(2.0, 190.0)), 2)
    if transaction_type == "peer_transfer":
        return round(float(RNG.gamma(2.0, 95.0)), 2)
    if transaction_type == "airtime_data":
        return round(float(RNG.gamma(1.8, 36.0)), 2)
    if transaction_type == "savings_transfer":
        return round(float(RNG.gamma(2.1, 120.0)), 2)
    if transaction_type == "connect_topup":
        return round(float(RNG.gamma(1.8, 55.0)), 2)
    if transaction_type == "credit_repayment":
        return round(float(RNG.gamma(2.0, 180.0)), 2)
    if transaction_type == "credit_draw":
        return round(float(RNG.gamma(2.2, 450.0)), 2)
    if transaction_type == "insurance_premium":
        return round(float(RNG.uniform(85.0, 245.0)), 2)
    return round(float(RNG.gamma(2.0, 100.0)), 2)


def transaction_direction(transaction_type: str) -> str:
    if transaction_type in {"salary_inflow", "credit_draw"}:
        return "inflow"
    return "outflow"


def transaction_fee(transaction_type: str) -> float:
    if transaction_type in {"cash_withdrawal", "eft_transfer"}:
        return round(float(RNG.uniform(2.5, 12.0)), 2)
    if transaction_type in {"airtime_data", "connect_topup"}:
        return round(float(RNG.uniform(0.5, 2.5)), 2)
    if transaction_type == "peer_transfer":
        return round(float(RNG.uniform(1.0, 4.0)), 2)
    return 0.0


def failure_reason_for_transaction(transaction_type: str, segment: str) -> str:
    if transaction_type in {"card_purchase", "peer_transfer", "eft_transfer"}:
        options = {"insufficient_funds": 0.37, "merchant_decline": 0.27, "network_timeout": 0.22, "auth_timeout": 0.14}
    elif transaction_type == "debit_order":
        options = {"insufficient_funds": 0.46, "debit_order_dispute": 0.31, "network_timeout": 0.12, "auth_timeout": 0.11}
    elif transaction_type in {"bill_pay", "insurance_premium", "credit_repayment"}:
        options = {"insufficient_funds": 0.44, "auth_timeout": 0.22, "network_timeout": 0.20, "merchant_decline": 0.14}
    else:
        options = {"network_timeout": 0.34, "auth_timeout": 0.26, "merchant_decline": 0.18, "insufficient_funds": 0.22}
    if segment == "risk_exposed":
        options["insufficient_funds"] = options.get("insufficient_funds", 0.0) + 0.12
    return choice_from_prob_map(options)


def generic_transaction_weights(row: pd.Series) -> dict[str, float]:
    weights = {
        "card_purchase": 0.30,
        "eft_transfer": 0.10,
        "cash_withdrawal": 0.07,
        "bill_pay": 0.10,
        "debit_order": 0.10,
        "peer_transfer": 0.10,
        "airtime_data": 0.11,
    }
    if row["savings_adopted"]:
        weights["savings_transfer"] = 0.07
    if row["connect_adopted"]:
        weights["connect_topup"] = weights.get("connect_topup", 0.0) + 0.05
    if row["credit_adopted"]:
        weights["credit_repayment"] = weights.get("credit_repayment", 0.0) + 0.05
        weights["credit_draw"] = weights.get("credit_draw", 0.0) + 0.03
    if str(row["generated_segment"]) in {"digital_active", "ecosystem_plus"}:
        weights["cash_withdrawal"] -= 0.03
        weights["card_purchase"] += 0.05
        weights["peer_transfer"] += 0.02
    if str(row["generated_segment"]) == "risk_exposed":
        weights["debit_order"] += 0.04
        weights["cash_withdrawal"] += 0.03
    return {key: max(0.01, value) for key, value in weights.items()}


def generate_transactions(users: pd.DataFrame, monthly_state: pd.DataFrame) -> pd.DataFrame:
    user_lookup = users.set_index("user_id")
    rows: list[dict[str, object]] = []
    counter = 1

    for state in monthly_state.itertuples(index=False):
        user = user_lookup.loc[state.user_id]
        tx_specs: list[str] = []
        if state.salary_inflow_flag:
            tx_specs.append("salary_inflow")
        if state.insurance_adopted and state.active_flag and RNG.random() < 0.92:
            tx_specs.append("insurance_premium")
        if state.connect_adopted and state.active_flag and RNG.random() < 0.58:
            tx_specs.append("connect_topup")
        if state.credit_adopted and state.active_flag:
            if RNG.random() < 0.76:
                tx_specs.append("credit_repayment")
            if RNG.random() < 0.17:
                tx_specs.append("credit_draw")

        weights = generic_transaction_weights(pd.Series(state._asdict()))
        generic_types = RNG.choice(
            list(weights.keys()),
            size=int(state.transaction_count),
            p=np.array(list(weights.values()), dtype=float) / np.sum(list(weights.values())),
        )
        tx_specs.extend(list(map(str, generic_types)))

        failure_candidates = [idx for idx, tx_type in enumerate(tx_specs) if tx_type != "salary_inflow"]
        failed_n = min(int(state.failed_transactions), len(failure_candidates))
        failed_indices = (
            set(RNG.choice(failure_candidates, size=failed_n, replace=False).tolist()) if failed_n else set()
        )

        for idx, transaction_type in enumerate(tx_specs):
            success_flag = idx not in failed_indices
            rows.append(
                {
                    "transaction_id": f"TXN{counter:08d}",
                    "user_id": state.user_id,
                    "transaction_at": month_random_timestamp(pd.Timestamp(state.month_start)),
                    "month": state.month,
                    "transaction_type": transaction_type,
                    "direction": transaction_direction(transaction_type),
                    "amount_zar": transaction_amount(transaction_type, float(user["monthly_income_zar"])),
                    "status": "success" if success_flag else "failed",
                    "failure_reason": "" if success_flag else failure_reason_for_transaction(transaction_type, str(state.generated_segment)),
                    "fee_zar": 0.0 if not success_flag else transaction_fee(transaction_type),
                    "product_surface": "app" if state.active_flag else "assisted",
                }
            )
            counter += 1

    return pd.DataFrame(rows).sort_values("transaction_at").reset_index(drop=True)


def support_reason(row: pd.Series) -> str:
    if int(row["failed_transactions"]) >= 3:
        return choice_from_prob_map({"payment_failure": 0.41, "card_decline": 0.19, "debit_order_dispute": 0.25, "transfer_delay": 0.15})
    if int(row["failed_logins"]) >= 2:
        return choice_from_prob_map({"login_access": 0.58, "otp_timeout": 0.22, "profile_reset": 0.20})
    if bool(row["insurance_adopted"]):
        return choice_from_prob_map({"statement_request": 0.32, "insurance_query": 0.27, "card_limit_query": 0.21, "connect_support": 0.20})
    return choice_from_prob_map({"statement_request": 0.34, "card_limit_query": 0.26, "transfer_delay": 0.20, "login_access": 0.20})


def generate_support_events(monthly_state: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    counter = 1

    for row in monthly_state.to_dict("records"):
        contact_count = int(row["support_contacts"])
        if contact_count == 0:
            continue

        repeat_flag = contact_count >= 2
        for _ in range(contact_count):
            channel = choice_from_prob_map({"in_app_chat": 0.42, "call_centre": 0.39, "branch": 0.19})
            resolution_hours = float(np.clip(RNG.gamma(2.3, 6.5), 0.5, 72.0))
            if channel == "branch":
                resolution_hours *= 0.85
            rows.append(
                {
                    "support_event_id": f"SUP{counter:07d}",
                    "user_id": row["user_id"],
                    "event_at": month_random_timestamp(pd.Timestamp(row["month_start"])),
                    "month": row["month"],
                    "reason": support_reason(pd.Series(row)),
                    "channel": channel,
                    "resolution_hours": round(resolution_hours, 1),
                    "resolved_first_contact": bool(RNG.random() < np.select([[channel == "branch"], [repeat_flag]], [0.76, 0.41], default=0.63)),
                    "repeat_contact_flag": repeat_flag,
                }
            )
            counter += 1

    return pd.DataFrame(rows).sort_values("event_at").reset_index(drop=True)


def build_balances(users: pd.DataFrame, monthly_state: pd.DataFrame, transactions: pd.DataFrame) -> pd.DataFrame:
    success_tx = transactions[transactions["status"].eq("success")].copy()
    monthly_success = (
        success_tx.groupby(["user_id", "month", "direction"])
        .agg(amount_zar=("amount_zar", "sum"), fee_zar=("fee_zar", "sum"))
        .reset_index()
    )
    tx_amounts = (
        monthly_success.pivot_table(
            index=["user_id", "month"],
            columns="direction",
            values="amount_zar",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    fee_amounts = success_tx.groupby(["user_id", "month"], as_index=False)["fee_zar"].sum()
    savings_contrib = (
        success_tx[success_tx["transaction_type"].eq("savings_transfer")]
        .groupby(["user_id", "month"], as_index=False)["amount_zar"]
        .sum()
        .rename(columns={"amount_zar": "savings_contribution_zar"})
    )
    credit_draws = (
        success_tx[success_tx["transaction_type"].eq("credit_draw")]
        .groupby(["user_id", "month"], as_index=False)["amount_zar"]
        .sum()
        .rename(columns={"amount_zar": "credit_draw_zar"})
    )
    credit_repays = (
        success_tx[success_tx["transaction_type"].eq("credit_repayment")]
        .groupby(["user_id", "month"], as_index=False)["amount_zar"]
        .sum()
        .rename(columns={"amount_zar": "credit_repayment_zar"})
    )

    state_lookup = monthly_state.set_index(["user_id", "month"])
    tx_lookup = tx_amounts.set_index(["user_id", "month"]) if not tx_amounts.empty else pd.DataFrame()
    fee_lookup = fee_amounts.set_index(["user_id", "month"]) if not fee_amounts.empty else pd.DataFrame()
    savings_lookup = savings_contrib.set_index(["user_id", "month"]) if not savings_contrib.empty else pd.DataFrame()
    credit_draw_lookup = credit_draws.set_index(["user_id", "month"]) if not credit_draws.empty else pd.DataFrame()
    credit_repay_lookup = credit_repays.set_index(["user_id", "month"]) if not credit_repays.empty else pd.DataFrame()

    rows: list[dict[str, object]] = []

    for user in users.itertuples(index=False):
        tx_balance = float(user.initial_tx_balance_zar)
        savings_balance = float(user.initial_savings_balance_zar)
        credit_balance = float(user.initial_credit_outstanding_zar)

        for month in MONTH_LABELS:
            inflow = float(tx_lookup.loc[(user.user_id, month), "inflow"]) if (not tx_lookup.empty and (user.user_id, month) in tx_lookup.index and "inflow" in tx_lookup.columns) else 0.0
            outflow = float(tx_lookup.loc[(user.user_id, month), "outflow"]) if (not tx_lookup.empty and (user.user_id, month) in tx_lookup.index and "outflow" in tx_lookup.columns) else 0.0
            fees = float(fee_lookup.loc[(user.user_id, month), "fee_zar"]) if (not fee_lookup.empty and (user.user_id, month) in fee_lookup.index) else 0.0
            savings_contribution = float(savings_lookup.loc[(user.user_id, month), "savings_contribution_zar"]) if (not savings_lookup.empty and (user.user_id, month) in savings_lookup.index) else 0.0
            credit_draw = float(credit_draw_lookup.loc[(user.user_id, month), "credit_draw_zar"]) if (not credit_draw_lookup.empty and (user.user_id, month) in credit_draw_lookup.index) else 0.0
            credit_repayment = float(credit_repay_lookup.loc[(user.user_id, month), "credit_repayment_zar"]) if (not credit_repay_lookup.empty and (user.user_id, month) in credit_repay_lookup.index) else 0.0
            state_row = state_lookup.loc[(user.user_id, month)]

            tx_balance = max(25.0, tx_balance + inflow - outflow - fees)
            savings_balance = max(0.0, savings_balance * 1.003 + savings_contribution)
            if int(state_row["failed_transactions"]) >= 4 and savings_balance > 0 and bool(user.generated_segment == "risk_exposed") and RNG.random() < 0.28:
                savings_balance *= 0.82
            credit_balance = max(0.0, credit_balance * 1.018 + credit_draw - credit_repayment)

            rows.append(
                {
                    "user_id": user.user_id,
                    "snapshot_month": month,
                    "transaction_balance_zar": round(tx_balance, 2),
                    "savings_balance_zar": round(savings_balance, 2),
                    "credit_outstanding_zar": round(credit_balance, 2),
                    "successful_inflows_zar": round(inflow, 2),
                    "successful_outflows_zar": round(outflow, 2),
                    "fees_zar": round(fees, 2),
                    "salary_inflow_flag": bool(state_row["salary_inflow_flag"]),
                    "product_depth": int(state_row["product_depth"]),
                    "arrears_flag": bool(credit_balance > 0 and int(state_row["failed_transactions"]) >= 3 and user.generated_segment == "risk_exposed"),
                }
            )

    return pd.DataFrame(rows)


def build_product_usage(users: pd.DataFrame, logins: pd.DataFrame, transactions: pd.DataFrame, balances: pd.DataFrame) -> pd.DataFrame:
    last_30_start = pd.Timestamp("2026-03-01 00:00:00")
    successful_logins = logins[logins["success_flag"]].copy()
    success_tx = transactions[transactions["status"].eq("success")].copy()
    latest_balance = balances[balances["snapshot_month"].eq("2026-03")].set_index("user_id")

    login_90 = successful_logins.groupby("user_id").size().to_dict()
    login_30 = successful_logins[successful_logins["login_at"] >= last_30_start].groupby("user_id").size().to_dict()
    tx_90 = success_tx.groupby(["user_id", "transaction_type"]).size().to_dict()
    tx_30 = success_tx[success_tx["transaction_at"] >= last_30_start].groupby(["user_id", "transaction_type"]).size().to_dict()

    rows: list[dict[str, object]] = []
    for user in users.itertuples(index=False):
        product_flags = {
            "core_banking": True,
            "savings": bool(user.savings_adopted),
            "credit": bool(user.credit_adopted),
            "insurance": bool(user.insurance_adopted),
            "value_services": bool(user.value_services_adopted),
            "connect": bool(user.connect_adopted),
        }
        adopted_dates = {
            "core_banking": user.core_banking_adopted_at,
            "savings": user.savings_adopted_at,
            "credit": user.credit_adopted_at,
            "insurance": user.insurance_adopted_at,
            "value_services": user.value_services_adopted_at,
            "connect": user.connect_adopted_at,
        }
        usage_90 = {
            "core_banking": login_90.get(user.user_id, 0) + sum(tx_90.get((user.user_id, tx_type), 0) for tx_type in ["card_purchase", "eft_transfer", "cash_withdrawal", "bill_pay", "debit_order", "peer_transfer", "salary_inflow"]),
            "savings": tx_90.get((user.user_id, "savings_transfer"), 0),
            "credit": tx_90.get((user.user_id, "credit_draw"), 0) + tx_90.get((user.user_id, "credit_repayment"), 0),
            "insurance": tx_90.get((user.user_id, "insurance_premium"), 0),
            "value_services": tx_90.get((user.user_id, "airtime_data"), 0) + tx_90.get((user.user_id, "bill_pay"), 0),
            "connect": tx_90.get((user.user_id, "connect_topup"), 0),
        }
        usage_30 = {
            "core_banking": login_30.get(user.user_id, 0) + sum(tx_30.get((user.user_id, tx_type), 0) for tx_type in ["card_purchase", "eft_transfer", "cash_withdrawal", "bill_pay", "debit_order", "peer_transfer", "salary_inflow"]),
            "savings": tx_30.get((user.user_id, "savings_transfer"), 0),
            "credit": tx_30.get((user.user_id, "credit_draw"), 0) + tx_30.get((user.user_id, "credit_repayment"), 0),
            "insurance": tx_30.get((user.user_id, "insurance_premium"), 0),
            "value_services": tx_30.get((user.user_id, "airtime_data"), 0) + tx_30.get((user.user_id, "bill_pay"), 0),
            "connect": tx_30.get((user.user_id, "connect_topup"), 0),
        }

        for product in PRODUCTS:
            adopted_flag = product_flags[product]
            active_30d = bool(usage_30[product] > 0 or (product == "credit" and adopted_flag and latest_balance.loc[user.user_id, "credit_outstanding_zar"] > 0))
            active_90d = bool(usage_90[product] > 0 or (product == "savings" and adopted_flag and latest_balance.loc[user.user_id, "savings_balance_zar"] > 0))
            status = "not_adopted"
            if adopted_flag and active_30d:
                status = "active"
            elif adopted_flag and active_90d:
                status = "light_active"
            elif adopted_flag:
                status = "dormant"
            rows.append(
                {
                    "user_id": user.user_id,
                    "product_name": product,
                    "adopted_flag": adopted_flag,
                    "adopted_at": adopted_dates[product],
                    "active_30d": active_30d,
                    "active_90d": active_90d,
                    "usage_events_30d": int(usage_30[product]),
                    "usage_events_90d": int(usage_90[product]),
                    "status": status,
                }
            )

    return pd.DataFrame(rows)


def write_csvs(
    users: pd.DataFrame,
    logins: pd.DataFrame,
    transactions: pd.DataFrame,
    product_usage: pd.DataFrame,
    balances: pd.DataFrame,
    support_events: pd.DataFrame,
    monthly_state: pd.DataFrame,
) -> None:
    users.to_csv(DATA_DIR / "users.csv", index=False)
    logins.to_csv(DATA_DIR / "logins.csv", index=False)
    transactions.to_csv(DATA_DIR / "transactions.csv", index=False)
    product_usage.to_csv(DATA_DIR / "product_usage.csv", index=False)
    balances.to_csv(DATA_DIR / "balances.csv", index=False)
    support_events.to_csv(DATA_DIR / "support_events.csv", index=False)
    monthly_state.to_csv(OUTPUT_DIR / "user_month_state.csv", index=False)


def build_outputs(
    users: pd.DataFrame,
    logins: pd.DataFrame,
    transactions: pd.DataFrame,
    product_usage: pd.DataFrame,
    balances: pd.DataFrame,
    support_events: pd.DataFrame,
    monthly_state: pd.DataFrame,
) -> dict[str, object]:
    adoption_funnel = pd.DataFrame(
        {
            "step": [
                "opened_account",
                "digitally_active_90d",
                "primary_banked_digital",
                "two_plus_products",
                "deep_ecosystem",
                "retained_deep_ecosystem",
            ],
            "count": [
                len(users),
                int(users["digital_active_90d"].sum()),
                int((users["digital_active_90d"] & users["primary_banked_90d"]).sum()),
                int((users["digital_active_90d"] & users["primary_banked_90d"] & users["product_depth_90d"].ge(3)).sum()),
                int((users["digital_active_90d"] & users["primary_banked_90d"] & users["product_depth_90d"].ge(4)).sum()),
                int((users["digital_active_90d"] & users["primary_banked_90d"] & users["product_depth_90d"].ge(4) & users["retained_90d"]).sum()),
            ],
        }
    )
    adoption_funnel["overall_rate"] = adoption_funnel["count"] / adoption_funnel.loc[0, "count"]
    adoption_funnel["step_to_step_rate"] = adoption_funnel["count"] / adoption_funnel["count"].shift(1)
    adoption_funnel.loc[0, "step_to_step_rate"] = 1.0
    adoption_funnel.to_csv(OUTPUT_DIR / "adoption_funnel.csv", index=False)

    segment_summary = (
        users.groupby("analytical_segment")
        .agg(
            users=("user_id", "count"),
            avg_logins_90d=("successful_logins_90d", "mean"),
            avg_failed_txn_90d=("failed_transactions_90d", "mean"),
            avg_product_depth=("product_depth_90d", "mean"),
            retained_90d_rate=("retained_90d", "mean"),
            primary_banked_rate=("primary_banked_90d", "mean"),
        )
        .reset_index()
        .sort_values("users", ascending=False)
    )
    segment_summary.to_csv(OUTPUT_DIR / "segment_summary.csv", index=False)

    product_attach = (
        product_usage[product_usage["product_name"].ne("core_banking")]
        .groupby("product_name")
        .agg(users_with_product=("adopted_flag", "sum"))
        .reset_index()
    )
    primary_banked_users = set(users.loc[users["primary_banked_90d"], "user_id"])
    product_attach["attach_rate_all"] = product_attach["users_with_product"] / len(users)
    product_attach["attach_rate_primary_banked"] = (
        product_usage[
            product_usage["product_name"].ne("core_banking")
            & product_usage["user_id"].isin(primary_banked_users)
            & product_usage["adopted_flag"]
        ]
        .groupby("product_name")
        .size()
        .reindex(product_attach["product_name"])
        .fillna(0)
        .to_numpy()
        / max(1, len(primary_banked_users))
    )
    product_attach = product_attach.sort_values("attach_rate_primary_banked", ascending=False)
    product_attach.to_csv(OUTPUT_DIR / "product_attach_summary.csv", index=False)

    adopted_wide = (
        product_usage[product_usage["adopted_flag"]]
        .assign(flag=True)
        .pivot_table(index="user_id", columns="product_name", values="flag", fill_value=False, aggfunc="max")
        .reindex(columns=PRODUCTS, fill_value=False)
    )
    cross_sell_rows = []
    for base_product in PRODUCTS:
        base_users = adopted_wide.index[adopted_wide[base_product].astype(bool)]
        for attached_product in PRODUCTS:
            if base_product == attached_product:
                attach_rate = 1.0
            elif len(base_users) == 0:
                attach_rate = 0.0
            else:
                attach_rate = float(adopted_wide.loc[base_users, attached_product].mean())
            cross_sell_rows.append(
                {
                    "base_product": base_product,
                    "attached_product": attached_product,
                    "attach_rate": round(attach_rate, 4),
                    "base_users": int(len(base_users)),
                }
            )
    cross_sell = pd.DataFrame(cross_sell_rows)
    cross_sell.to_csv(OUTPUT_DIR / "cross_sell_matrix.csv", index=False)

    depth_retention = users.assign(
        depth_bucket=np.select(
            [
                users["product_depth_90d"].eq(1),
                users["product_depth_90d"].eq(2),
                users["product_depth_90d"].eq(3),
            ],
            ["Core only", "2 products", "3 products"],
            default="4+ products",
        )
    )
    depth_retention_summary = (
        depth_retention.groupby("depth_bucket")
        .agg(
            users=("user_id", "count"),
            retained_30d_rate=("retained_30d", "mean"),
            retained_90d_rate=("retained_90d", "mean"),
            avg_failed_txn_90d=("failed_transactions_90d", "mean"),
        )
        .reset_index()
    )
    depth_order = pd.Categorical(depth_retention_summary["depth_bucket"], categories=["Core only", "2 products", "3 products", "4+ products"], ordered=True)
    depth_retention_summary = depth_retention_summary.assign(depth_order=depth_order).sort_values("depth_order").drop(columns="depth_order")
    depth_retention_summary.to_csv(OUTPUT_DIR / "retention_by_depth.csv", index=False)

    support_users = set(support_events["user_id"].unique())
    failure_impact_source = monthly_state.sort_values(["user_id", "month_start"]).copy()
    failure_impact_source["next_month_active_flag"] = failure_impact_source.groupby("user_id")["active_flag"].shift(-1)
    failure_impact_source = failure_impact_source[failure_impact_source["next_month_active_flag"].notna()].copy()
    failure_impact_source["failure_exposure"] = np.select(
        [
            failure_impact_source["failed_transactions"].eq(0),
            failure_impact_source["failed_transactions"].eq(1),
        ],
        ["none", "single"],
        default="repeat",
    )
    failure_impact_source["support_contact_flag"] = failure_impact_source["support_contacts"].gt(0)
    failure_impact_source["next_month_churn_rate_flag"] = ~failure_impact_source["next_month_active_flag"].astype(bool)
    failure_impact = (
        failure_impact_source.groupby("failure_exposure")
        .agg(
            observations=("user_id", "count"),
            avg_failed_txn=("failed_transactions", "mean"),
            support_contact_rate=("support_contact_flag", "mean"),
            next_month_churn_rate=("next_month_churn_rate_flag", "mean"),
            next_month_active_rate=("next_month_active_flag", "mean"),
            avg_product_depth=("product_depth", "mean"),
        )
        .reset_index()
    )
    failure_impact["failure_exposure"] = pd.Categorical(
        failure_impact["failure_exposure"],
        categories=["none", "single", "repeat"],
        ordered=True,
    )
    failure_impact = failure_impact.sort_values("failure_exposure")
    failure_impact.to_csv(OUTPUT_DIR / "failure_impact_summary.csv", index=False)

    monthly_summary = (
        monthly_state.groupby("month")
        .agg(
            active_users=("active_flag", "sum"),
            successful_logins=("successful_logins", "sum"),
            failed_transactions=("failed_transactions", "sum"),
            support_contacts=("support_contacts", "sum"),
            primary_banked_users=("primary_banked_flag", "sum"),
        )
        .reset_index()
    )
    monthly_summary.to_csv(OUTPUT_DIR / "monthly_activity_summary.csv", index=False)

    repeat_row = failure_impact.loc[failure_impact["failure_exposure"].eq("repeat")].iloc[0]
    none_row = failure_impact.loc[failure_impact["failure_exposure"].eq("none")].iloc[0]
    deepest_row = depth_retention_summary.loc[depth_retention_summary["depth_bucket"].eq("4+ products")].iloc[0]
    shallow_row = depth_retention_summary.loc[depth_retention_summary["depth_bucket"].eq("Core only")].iloc[0]
    top_attach = product_attach.iloc[0]
    ladder_two_plus = users["digital_active_90d"] & users["primary_banked_90d"] & users["product_depth_90d"].ge(3)
    ladder_deep = users["digital_active_90d"] & users["primary_banked_90d"] & users["product_depth_90d"].ge(4)
    summary_metrics = {
        "users": int(len(users)),
        "digital_active_rate": round(float(users["digital_active_90d"].mean()), 4),
        "primary_banked_rate": round(float(users["primary_banked_90d"].mean()), 4),
        "two_plus_products_rate": round(float(ladder_two_plus.mean()), 4),
        "deep_ecosystem_rate": round(float(ladder_deep.mean()), 4),
        "retained_90d_rate": round(float(users["retained_90d"].mean()), 4),
        "repeat_failure_share": round(float(users["failure_exposure"].eq("repeat").mean()), 4),
        "repeat_failure_churn_gap": round(float(repeat_row["next_month_churn_rate"] - none_row["next_month_churn_rate"]), 4),
        "depth_retention_lift": round(float(deepest_row["retained_90d_rate"] - shallow_row["retained_90d_rate"]), 4),
        "top_attach_product": str(top_attach["product_name"]),
        "top_attach_primary_banked_rate": round(float(top_attach["attach_rate_primary_banked"]), 4),
        "avg_product_depth": round(float(users["product_depth_90d"].mean()), 2),
        "support_contact_rate": round(float(users["user_id"].isin(support_users).mean()), 4),
    }
    with open(OUTPUT_DIR / "summary_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(summary_metrics, handle, indent=2)

    return {
        "adoption_funnel": adoption_funnel,
        "segment_summary": segment_summary,
        "product_attach": product_attach,
        "cross_sell": cross_sell,
        "depth_retention": depth_retention_summary,
        "failure_impact": failure_impact,
        "monthly_summary": monthly_summary,
        "summary_metrics": summary_metrics,
    }


def create_charts(artifacts: dict[str, object]) -> None:
    plt.style.use("ggplot")

    funnel = artifacts["adoption_funnel"].copy()
    fig, ax = plt.subplots(figsize=(10, 6))
    labels = [
        "Opened account",
        "Digitally active",
        "Primary-banked digital",
        "2+ products",
        "Deep ecosystem",
        "Retained deep users",
    ]
    ax.barh(labels[::-1], funnel["count"].to_list()[::-1], color=["#0f7173", "#237a9e", "#2c699a", "#f4a259", "#d95d39", "#8d99ae"][::-1])
    ax.set_title("Capitec adoption ladder")
    ax.set_xlabel("Users")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "adoption_ladder.png", dpi=180)
    plt.close(fig)

    cross_sell = artifacts["cross_sell"].copy()
    heatmap = cross_sell.pivot(index="base_product", columns="attached_product", values="attach_rate").reindex(index=PRODUCTS, columns=PRODUCTS)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    im = ax.imshow(heatmap.values, cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(PRODUCTS)))
    ax.set_yticks(np.arange(len(PRODUCTS)))
    ax.set_xticklabels([label.replace("_", " ").title() for label in PRODUCTS], rotation=30, ha="right")
    ax.set_yticklabels([label.replace("_", " ").title() for label in PRODUCTS])
    ax.set_title("Cross-sell intensity across products")
    for i in range(len(PRODUCTS)):
        for j in range(len(PRODUCTS)):
            ax.text(j, i, f"{heatmap.values[i, j] * 100:.0f}%", ha="center", va="center", color="#10241d", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Attach rate")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cross_sell_matrix.png", dpi=180)
    plt.close(fig)

    depth_retention = artifacts["depth_retention"].copy()
    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(len(depth_retention))
    width = 0.32
    ax.bar(x - width / 2, depth_retention["retained_30d_rate"] * 100, width=width, color="#237a9e", label="30-day retention")
    ax.bar(x + width / 2, depth_retention["retained_90d_rate"] * 100, width=width, color="#0f7173", label="90-day retention")
    ax.set_xticks(x)
    ax.set_xticklabels(depth_retention["depth_bucket"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Retention rate (%)")
    ax.set_title("Retention rises with product depth")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "retention_by_depth.png", dpi=180)
    plt.close(fig)

    failure_impact = artifacts["failure_impact"].copy()
    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(len(failure_impact))
    width = 0.25
    ax.bar(x - width, failure_impact["support_contact_rate"] * 100, width=width, color="#d95d39", label="Support contact rate")
    ax.bar(x, failure_impact["next_month_churn_rate"] * 100, width=width, color="#8d99ae", label="Next-month churn")
    ax.bar(x + width, failure_impact["next_month_active_rate"] * 100, width=width, color="#0f7173", label="Next-month activity")
    ax.set_xticks(x)
    ax.set_xticklabels([label.title() for label in failure_impact["failure_exposure"].astype(str)])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Rate (%)")
    ax.set_title("Repeated failure raises support load and next-cycle churn")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "failure_impact.png", dpi=180)
    plt.close(fig)

    for filename in [
        "adoption_ladder.png",
        "cross_sell_matrix.png",
        "retention_by_depth.png",
        "failure_impact.png",
    ]:
        shutil.copy2(OUTPUT_DIR / filename, DOCS_ASSETS_DIR / filename)


def write_summary_docs(artifacts: dict[str, object]) -> None:
    metrics = artifacts["summary_metrics"]

    summary = f"""# Capitec Product Intelligence Summary

## Problem statement
Capitec is not only an account-growth story. The more useful product question is how digitally active customers move into deeper ecosystem use, and where repeated failure starts to weaken that path.

## Workflow
This model follows the consumer banking journey across activation, product attach, repeat usage, support contact, and retention across a 90-day period.

## KPI tree
- Activation: digitally active rate, primary-banked rate
- Product depth: 2+ product rate, deep ecosystem rate, attach rates by product
- Retention: 30-day and 90-day retention, retention by product depth
- Trust friction: failed transaction exposure, support-contact rate, next-month churn gap

## Key insights
- {metrics['digital_active_rate'] * 100:.1f}% of modeled users stay digitally active over 90 days.
- {metrics['primary_banked_rate'] * 100:.1f}% behave like primary-banked customers in the period.
- {metrics['deep_ecosystem_rate'] * 100:.1f}% reach deep ecosystem status within the digitally active, primary-banked ladder, and deeper users retain {metrics['depth_retention_lift'] * 100:.1f} percentage points better than core-only users.
- Repeat-failure months raise next-month churn by {metrics['repeat_failure_churn_gap'] * 100:.1f} percentage points versus clean transaction months.
- `{metrics['top_attach_product']}` is the easiest non-core attach product among primary-banked users at {metrics['top_attach_primary_banked_rate'] * 100:.1f}% attach.

## Recommendations
- Review repeated transaction failure before pushing harder on cross-sell.
- Start with savings and value-services when moving primary-banked users beyond core banking.
- Track repeat-failure exposure alongside support demand and next-month churn.
- Use deeper ecosystem adoption as a watchpoint for whether product depth is becoming more durable.
"""
    (DOCS_DIR / "summary_insights.md").write_text(summary, encoding="utf-8")

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Capitec - Consumer Fintech Ecosystem Adoption Intelligence</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Space+Grotesk:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {{
      --navy: #0d1b2a;
      --teal: #0f7173;
      --blue: #237a9e;
      --sand: #efe7da;
      --paper: #f7f4ee;
      --ink: #132030;
      --muted: #667085;
      --coral: #d95d39;
      --rule: rgba(19, 32, 48, 0.12);
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: var(--paper); color: var(--ink); font-family: "Space Grotesk", Arial, sans-serif; line-height: 1.6; }}
    img {{ width: 100%; display: block; border: 1px solid var(--rule); background: #fff; }}
    .hero {{ background: linear-gradient(135deg, #0d1b2a 0%, #132840 65%, #0f7173 100%); color: #fff; padding: 48px 0 40px; }}
    .wrap {{ width: min(1180px, calc(100% - 40px)); margin: 0 auto; }}
    .eyebrow {{ font-family: "IBM Plex Mono", monospace; font-size: 11px; letter-spacing: 0.18em; text-transform: uppercase; color: #9fd9d3; margin-bottom: 14px; }}
    h1 {{ margin: 0 0 14px; font-size: clamp(38px, 5vw, 70px); line-height: 0.98; letter-spacing: -0.03em; }}
    .hero p {{ max-width: 760px; margin: 0 0 20px; color: rgba(255,255,255,0.82); }}
    .hero-meta {{ display: flex; flex-wrap: wrap; gap: 20px; padding-top: 16px; border-top: 1px solid rgba(255,255,255,0.16); font-family: "IBM Plex Mono", monospace; font-size: 11px; text-transform: uppercase; color: rgba(255,255,255,0.55); }}
    .hero-meta span {{ color: rgba(255,255,255,0.92); }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 14px; margin-top: -24px; }}
    .kpi-card {{ background: #fff; border: 1px solid var(--rule); padding: 18px; box-shadow: 0 18px 36px rgba(13, 27, 42, 0.06); }}
    .kpi-label {{ font-family: "IBM Plex Mono", monospace; font-size: 10px; letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted); margin-bottom: 8px; }}
    .kpi-value {{ font-size: 28px; font-weight: 700; line-height: 1; color: var(--navy); }}
    .kpi-meta {{ margin-top: 7px; font-size: 12px; color: var(--muted); }}
    main {{ padding: 40px 0 56px; }}
    section {{ margin-bottom: 42px; }}
    .section-label {{ font-family: "IBM Plex Mono", monospace; font-size: 10px; letter-spacing: 0.18em; text-transform: uppercase; color: var(--muted); margin-bottom: 8px; }}
    h2 {{ margin: 0 0 8px; font-size: clamp(28px, 3vw, 40px); line-height: 1.05; letter-spacing: -0.02em; }}
    .section-desc {{ margin: 0 0 22px; max-width: 760px; color: var(--muted); }}
    .grid-2, .rec-grid {{ display: grid; gap: 22px; }}
    .grid-2 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .rec-grid {{ grid-template-columns: repeat(4, minmax(0, 1fr)); }}
    .panel {{ background: #fff; border: 1px solid var(--rule); padding: 24px; }}
    .panel h3 {{ margin: 0 0 8px; font-size: 12px; text-transform: uppercase; letter-spacing: 0.16em; color: var(--muted); }}
    .panel p {{ margin: 0 0 16px; color: var(--muted); font-size: 13px; }}
    .insight-box {{ margin-top: 16px; padding: 14px 16px; border-left: 3px solid var(--teal); background: var(--sand); font-size: 13px; color: var(--ink); }}
    .signal-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }}
    .signal-card {{ background: var(--sand); padding: 16px; }}
    .signal-card strong {{ display: block; font-size: 28px; line-height: 1; margin-bottom: 6px; color: var(--navy); }}
    .signal-card span {{ font-family: "IBM Plex Mono", monospace; font-size: 10px; text-transform: uppercase; letter-spacing: 0.12em; color: var(--muted); }}
    .signal-card p {{ margin: 8px 0 0; font-size: 12px; color: var(--ink); }}
    .rec-card {{ position: relative; overflow: hidden; background: var(--navy); color: #fff; padding: 20px; }}
    .rec-card::before {{ content: attr(data-n); position: absolute; right: 10px; top: -8px; font-size: 74px; line-height: 1; color: rgba(255,255,255,0.05); font-weight: 700; }}
    .rec-tag {{ display: inline-block; margin-bottom: 12px; padding: 3px 8px; font-family: "IBM Plex Mono", monospace; font-size: 9px; letter-spacing: 0.16em; text-transform: uppercase; border-radius: 2px; }}
    .rec-tag.growth {{ background: var(--teal); }}
    .rec-tag.trust {{ background: var(--coral); }}
    .rec-tag.depth {{ background: var(--blue); }}
    .rec-tag.ops {{ background: #7b8794; }}
    .rec-card h3 {{ margin: 0 0 8px; font-size: 15px; }}
    .rec-card p {{ margin: 0; font-size: 12px; color: rgba(255,255,255,0.76); }}
    .method-note {{ margin-top: 20px; padding: 16px 18px; border: 1px solid var(--rule); background: #fff; color: var(--muted); font-size: 13px; }}
    footer {{ padding: 0 0 30px; }}
    .footer-line {{ border-top: 1px solid var(--rule); padding-top: 18px; font-family: "IBM Plex Mono", monospace; font-size: 10px; text-transform: uppercase; letter-spacing: 0.12em; color: var(--muted); }}
    @media (max-width: 980px) {{ .kpi-grid, .signal-grid, .rec-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    @media (max-width: 760px) {{
      .wrap {{ width: min(100% - 28px, 1180px); }}
      .kpi-grid, .grid-2, .signal-grid, .rec-grid {{ grid-template-columns: 1fr; }}
      .hero {{ padding: 38px 0 32px; }}
      main {{ padding-top: 30px; }}
    }}
  </style>
</head>
<body>
  <header class="hero">
    <div class="wrap">
      <div class="eyebrow">Synthetic flagship case study &middot; Consumer fintech &middot; Ecosystem adoption</div>
      <h1>Capitec: consumer fintech ecosystem adoption intelligence</h1>
      <p>This case is built around one question: what turns a digitally active customer into a trusted, retained, multi-product ecosystem user, and what breaks that path when failures start stacking up?</p>
      <div class="hero-meta">
        <div>Period <span>Jan-Mar 2026</span></div>
        <div>Dataset <span>{metrics['users']:,} users &middot; synthetic consumer banking model</span></div>
        <div>Focus <span>Activation, product depth, retention, trust friction</span></div>
      </div>
    </div>
  </header>
  <main>
    <div class="wrap">
      <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-label">Digitally active</div><div class="kpi-value">{metrics['digital_active_rate'] * 100:.1f}%</div><div class="kpi-meta">Users still active in the app over 90 days.</div></div>
        <div class="kpi-card"><div class="kpi-label">Primary banked</div><div class="kpi-value">{metrics['primary_banked_rate'] * 100:.1f}%</div><div class="kpi-meta">Customers behaving like their account sits at the center of money movement.</div></div>
        <div class="kpi-card"><div class="kpi-label">Deep ecosystem</div><div class="kpi-value">{metrics['deep_ecosystem_rate'] * 100:.1f}%</div><div class="kpi-meta">Users who reach deeper product depth within the digitally active, primary-banked ladder.</div></div>
        <div class="kpi-card"><div class="kpi-label">90-day retention</div><div class="kpi-value">{metrics['retained_90d_rate'] * 100:.1f}%</div><div class="kpi-meta">Retention across the full modeled quarter.</div></div>
        <div class="kpi-card"><div class="kpi-label">Repeat-failure churn gap</div><div class="kpi-value">{metrics['repeat_failure_churn_gap'] * 100:.1f}pp</div><div class="kpi-meta">Extra next-month churn after repeat failed transaction months.</div></div>
      </div>
      <section>
        <div class="section-label">01 &middot; Activation ladder</div>
        <h2>Growth matters less if the ecosystem path is thin.</h2>
        <p class="section-desc">The ladder below tracks the move from opened accounts into active, primary-banked, multi-product behavior. The point is not just to count customers. The point is to see how many reach durable product depth.</p>
        <div class="grid-2">
          <article class="panel"><h3>Adoption ladder</h3><p>Moving from activity into depth is the real step to watch.</p><img src="./assets/adoption_ladder.png" alt="Capitec adoption ladder"><div class="insight-box">Only {metrics['deep_ecosystem_rate'] * 100:.1f}% of modeled users reach deep ecosystem status inside the digitally active, primary-banked ladder, so the middle of the funnel is still doing most of the work.</div></article>
          <article class="panel"><h3>What the ladder says</h3><p>These are the first signals worth watching if the goal is broader, more durable product use.</p><div class="signal-grid"><div class="signal-card"><span>Activation</span><strong>{metrics['digital_active_rate'] * 100:.1f}%</strong><p>Digital use is strong enough to support self-serve growth.</p></div><div class="signal-card"><span>Depth</span><strong>{metrics['two_plus_products_rate'] * 100:.1f}%</strong><p>Multi-product depth is still narrower than the active customer base.</p></div><div class="signal-card"><span>Trust</span><strong>{metrics['repeat_failure_share'] * 100:.1f}%</strong><p>Repeat failure exposure is a smaller share, but it carries the sharpest churn risk in the model.</p></div></div></article>
        </div>
      </section>
      <section>
        <div class="section-label">02 &middot; Cross-sell and depth</div>
        <h2>Some products deepen the relationship faster than others.</h2>
        <p class="section-desc">Cross-sell should not be treated as one generic target. The real question is which products attach naturally once a user is already primary-banked, and which products signal deeper trust.</p>
        <div class="grid-2">
          <article class="panel"><h3>Cross-sell intensity</h3><p>Attach rates between products show which journeys reinforce each other.</p><img src="./assets/cross_sell_matrix.png" alt="Capitec cross-sell matrix"></article>
          <article class="panel"><h3>Attach signal</h3><p>`{metrics['top_attach_product']}` is the easiest non-core attach among primary-banked users at {metrics['top_attach_primary_banked_rate'] * 100:.1f}%.</p><div class="insight-box">This does not mean every attach is equal. Savings and value-service adoption can widen product depth quickly, but deeper trust still depends on keeping the main banking path reliable.</div></article>
        </div>
      </section>
      <section>
        <div class="section-label">03 &middot; Retention and trust</div>
        <h2>Depth helps retention. Failure breaks it.</h2>
        <p class="section-desc">Retention is strongest in the deeper-product groups. At the same time, repeated failed transactions are one of the clearest warning signs that the next month is becoming more fragile.</p>
        <div class="grid-2">
          <article class="panel"><h3>Retention by depth</h3><p>Product depth is closely linked to whether customers keep showing up.</p><img src="./assets/retention_by_depth.png" alt="Retention by product depth"><div class="insight-box">Users with 4+ products retain {metrics['depth_retention_lift'] * 100:.1f} percentage points better than core-only users in this model.</div></article>
          <article class="panel"><h3>Failure impact</h3><p>Repeat-failure months pull support demand up and make the next month more fragile.</p><img src="./assets/failure_impact.png" alt="Failure impact on next-month churn"><div class="insight-box">Repeat failure is the clearest trust-friction signal in this model because it lifts support demand and next-month churn at the same time.</div></article>
        </div>
      </section>
      <section>
        <div class="section-label">04 &middot; Next moves</div>
        <h2>What product leadership should do next.</h2>
        <p class="section-desc">These are practical decisions shaped by the modeled signals, not generic fintech advice.</p>
        <div class="rec-grid">
          <article class="rec-card" data-n="1"><div class="rec-tag growth">Growth</div><h3>Move shallow digital users into a second product before pushing broader cross-sell.</h3><p>The gap between active users and deeper-product users is still wide, so the first step is depth, not breadth.</p></article>
          <article class="rec-card" data-n="2"><div class="rec-tag trust">Trust</div><h3>Review repeated transaction failure in weekly product health checks.</h3><p>Repeat-failure months raise next-month churn by {metrics['repeat_failure_churn_gap'] * 100:.1f} percentage points versus clean transaction months.</p></article>
          <article class="rec-card" data-n="3"><div class="rec-tag depth">Product depth</div><h3>Use `{metrics['top_attach_product']}` and savings as the first expansion paths.</h3><p>Those are the easiest attach products among primary-banked users in this model, so they are the most defensible place to start.</p></article>
          <article class="rec-card" data-n="4"><div class="rec-tag ops">Operations</div><h3>Track support and failure together on failure-heavy journeys.</h3><p>When repeat failure clusters, support demand and next-month churn both worsen, so the issue should not sit in one team alone.</p></article>
        </div>
        <div class="method-note">This case study uses synthetic but behaviorally consistent data designed to reflect a large consumer fintech ecosystem. It is an operating model, not a claim of access to internal Capitec data.</div>
      </section>
    </div>
  </main>
  <footer><div class="wrap footer-line">Capitec product intelligence &middot; Synthetic consumer fintech model &middot; Jan-Mar 2026</div></footer>
</body>
</html>
"""
    (DOCS_DIR / "index.html").write_text(html, encoding="utf-8")
    (ROOT / "capitec-product-intelligence.html").write_text(html, encoding="utf-8")


def write_readme(artifacts: dict[str, object]) -> None:
    metrics = artifacts["summary_metrics"]
    readme = f"""# Capitec: Consumer Fintech Ecosystem Adoption Intelligence

Portfolio-grade product analytics case study built on realistic synthetic Capitec-shaped consumer banking data.

## Problem statement
Capitec is not only a transacting bank. It is a consumer fintech ecosystem. The real product question is how users move from basic banking activity into trusted, retained, multi-product use, and where friction breaks that path.

## Workflow
1. Create a synthetic user base with different banking, digital, and risk profiles
2. Simulate monthly activity across logins, transactions, support contact, and product adoption
3. Measure activation, product depth, retention, and trust friction
4. Turn the signals into product and business decisions

## KPI tree
- Activation: digitally active rate, primary-banked rate
- Adoption depth: 2+ product rate, deep ecosystem rate, attach rates by product
- Retention: 30-day retention, 90-day retention, retention by product depth
- Trust friction: failed transaction exposure, support-contact rate, next-month churn gap

## Dataset explanation
The project generates six linked synthetic datasets:

- `data/users.csv`: customer profile, income, tenure, base segment, and product state
- `data/logins.csv`: login attempts, channels, success flags, and access failures
- `data/transactions.csv`: transaction type, amount, success or failure, and failure reason
- `data/product_usage.csv`: product adoption state and active usage windows
- `data/balances.csv`: monthly transaction balance, savings balance, and credit exposure
- `data/support_events.csv`: support reasons, channels, repeat contact, and resolution time

## Key insights
- {metrics['digital_active_rate'] * 100:.1f}% of modeled users stay digitally active over 90 days.
- {metrics['primary_banked_rate'] * 100:.1f}% behave like primary-banked customers in the quarter.
- {metrics['deep_ecosystem_rate'] * 100:.1f}% reach deep ecosystem status.
- Deep users retain {metrics['depth_retention_lift'] * 100:.1f} percentage points better than core-only users.
- Repeated failure months raise next-month churn by {metrics['repeat_failure_churn_gap'] * 100:.1f} percentage points versus clean transaction months.
- `{metrics['top_attach_product']}` is the easiest non-core attach among primary-banked users at {metrics['top_attach_primary_banked_rate'] * 100:.1f}%.

## Business recommendations
- Convert digitally active but shallow users into deeper product users.
- Treat repeated payment failure as a trust and retention issue, not only a support issue.
- Use the easiest attach products as deliberate ecosystem growth paths.
- Track product depth as a practical signal of durable customer value.

## Project structure
```text
capitec-product-intelligence/
|-- data/
|-- docs/
|-- notebooks/
|-- outputs/
|-- build_case_study.py
|-- README.md
|-- requirements.txt
```

## Run locally
```bash
python build_case_study.py
```

This regenerates the datasets, notebook, output CSVs, charts, and the docs summary.
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")


def create_notebook() -> None:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Capitec Product Intelligence\n\nSynthetic product analytics case study focused on consumer fintech ecosystem adoption, retention, and trust friction."
        ),
        nbf.v4.new_code_cell(
            "import pandas as pd\n\nusers = pd.read_csv('../data/users.csv')\nlogins = pd.read_csv('../data/logins.csv')\ntransactions = pd.read_csv('../data/transactions.csv')\nproduct_usage = pd.read_csv('../data/product_usage.csv')\nbalances = pd.read_csv('../data/balances.csv')\nsupport_events = pd.read_csv('../data/support_events.csv')"
        ),
        nbf.v4.new_code_cell(
            "adoption_funnel = pd.read_csv('../outputs/adoption_funnel.csv')\nadoption_funnel"
        ),
        nbf.v4.new_code_cell(
            "users.groupby('analytical_segment').agg(\n    users=('user_id', 'count'),\n    retained_90d_rate=('retained_90d', 'mean'),\n    avg_product_depth=('product_depth_90d', 'mean'),\n    avg_failed_txn=('failed_transactions_90d', 'mean')\n).sort_values('users', ascending=False)"
        ),
        nbf.v4.new_code_cell(
            "pd.read_csv('../outputs/product_attach_summary.csv')"
        ),
        nbf.v4.new_code_cell(
            "pd.read_csv('../outputs/failure_impact_summary.csv')"
        ),
        nbf.v4.new_markdown_cell(
            "## Decision lens\nUse activation to find who is available for growth, product depth to find where value is becoming durable, and failure exposure to find where trust is being damaged before customers quietly churn."
        ),
    ]
    nb["cells"] = cells
    with open(NOTEBOOK_DIR / "capitec_product_intelligence.ipynb", "w", encoding="utf-8") as handle:
        nbf.write(nb, handle)


def main() -> None:
    ensure_dirs()
    users = generate_users()
    users_final, monthly_state = simulate_user_months(users)
    logins = generate_logins(monthly_state)
    transactions = generate_transactions(users_final, monthly_state)
    support_events = generate_support_events(monthly_state)
    balances = build_balances(users_final, monthly_state, transactions)
    product_usage = build_product_usage(users_final, logins, transactions, balances)
    write_csvs(users_final, logins, transactions, product_usage, balances, support_events, monthly_state)
    artifacts = build_outputs(users_final, logins, transactions, product_usage, balances, support_events, monthly_state)
    create_charts(artifacts)
    write_summary_docs(artifacts)
    write_readme(artifacts)
    create_notebook()
    print("Capitec product intelligence project generated successfully.")


if __name__ == "__main__":
    main()
