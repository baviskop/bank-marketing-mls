"""Strict Pydantic v2 request and response schemas with leakage protection."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import DEFAULT_CALL_COST, DEFAULT_REVENUE_PER_CONVERSION, LEAKAGE_COLUMNS

JobLiteral = Literal[
    "admin.",
    "blue-collar",
    "entrepreneur",
    "housemaid",
    "management",
    "retired",
    "self-employed",
    "services",
    "student",
    "technician",
    "unemployed",
    "unknown",
]
MaritalLiteral = Literal["divorced", "married", "single", "unknown"]
EducationLiteral = Literal[
    "basic.4y",
    "basic.6y",
    "basic.9y",
    "high.school",
    "illiterate",
    "professional.course",
    "university.degree",
    "unknown",
]
TriStateLiteral = Literal["no", "unknown", "yes"]
ContactLiteral = Literal["cellular", "telephone"]
MonthLiteral = Literal["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
DayOfWeekLiteral = Literal["mon", "tue", "wed", "thu", "fri"]
POutcomeLiteral = Literal["failure", "nonexistent", "success"]


class CustomerFeatures(BaseModel):
    """Strict 19-feature pre-call customer schema. Rejects post-call `duration` leakage."""

    model_config = ConfigDict(
        populate_by_name=True,
        extra="forbid",
        json_schema_extra={
            "example": {
                "age": 38,
                "job": "admin.",
                "marital": "married",
                "education": "university.degree",
                "default": "no",
                "housing": "yes",
                "loan": "no",
                "contact": "cellular",
                "month": "apr",
                "day_of_week": "thu",
                "campaign": 2,
                "pdays": 999,
                "previous": 0,
                "poutcome": "nonexistent",
                "emp.var.rate": -1.8,
                "cons.price.idx": 93.075,
                "cons.conf.idx": -47.1,
                "euribor3m": 1.405,
                "nr.employed": 5099.1,
            }
        },
    )

    age: int = Field(..., ge=17, le=100, description="Customer age in years")
    job: JobLiteral = Field(..., description="Type of job (keeps 'unknown')")
    marital: MaritalLiteral = Field(..., description="Marital status")
    education: EducationLiteral = Field(..., description="Education attainment")
    default: TriStateLiteral = Field(..., description="Has credit in default?")
    housing: TriStateLiteral = Field(..., description="Has housing loan?")
    loan: TriStateLiteral = Field(..., description="Has personal loan?")
    contact: ContactLiteral = Field(..., description="Contact communication channel")
    month: MonthLiteral = Field(..., description="Last contact month of year")
    day_of_week: DayOfWeekLiteral = Field(..., description="Last contact day of the week")
    campaign: int = Field(..., ge=1, le=100, description="Contacts performed during this campaign")
    pdays: int = Field(
        ...,
        ge=0,
        le=999,
        description="Days since prior contact (999 = not recently contacted)",
    )
    previous: int = Field(..., ge=0, le=50, description="Contacts performed before this campaign")
    poutcome: POutcomeLiteral = Field(..., description="Outcome of previous marketing campaign")
    emp_var_rate: float = Field(
        ...,
        alias="emp.var.rate",
        ge=-10.0,
        le=10.0,
        description="Employment variation rate (quarterly indicator)",
    )
    cons_price_idx: float = Field(
        ...,
        alias="cons.price.idx",
        ge=80.0,
        le=120.0,
        description="Consumer price index (monthly indicator)",
    )
    cons_conf_idx: float = Field(
        ...,
        alias="cons.conf.idx",
        ge=-80.0,
        le=20.0,
        description="Consumer confidence index (monthly indicator)",
    )
    euribor3m: float = Field(
        ...,
        ge=0.0,
        le=15.0,
        description="Euribor 3-month interest rate (daily indicator)",
    )
    nr_employed: float = Field(
        ...,
        alias="nr.employed",
        ge=4000.0,
        le=6000.0,
        description="Number of employees macroeconomic indicator (thousands)",
    )

    @model_validator(mode="before")
    @classmethod
    def reject_leakage_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for leak_col in LEAKAGE_COLUMNS:
                if leak_col in data:
                    raise ValueError(
                        f"Field '{leak_col}' is forbidden to prevent post-call target leakage."
                    )
        return data

    def to_raw_dict(self) -> dict[str, Any]:
        """Serialize with exact dataset column names (`emp.var.rate`, `nr.employed`, etc.)."""
        return self.model_dump(by_alias=True)


class SinglePredictRequest(BaseModel):
    """Single customer prediction request with optional ROI/threshold overrides."""

    model_config = ConfigDict(extra="forbid")

    customer: CustomerFeatures
    threshold: Optional[float] = Field(default=None, ge=0.01, le=0.99)
    call_cost: float = Field(default=DEFAULT_CALL_COST, ge=0.0, le=500.0)
    revenue_per_conversion: float = Field(default=DEFAULT_REVENUE_PER_CONVERSION, gt=0.0, le=10000.0)


class LocalDriver(BaseModel):
    feature: str
    label: str
    value: str
    impact: float
    direction: Literal["positive", "negative"]


class SinglePredictResponse(BaseModel):
    probability: float
    probability_pct: float
    priority_tier: Literal["High", "Medium", "Low"]
    recommended_action: str
    should_call: bool
    expected_profit: float
    threshold_used: float
    call_cost: float
    revenue_per_conversion: float
    top_drivers: list[LocalDriver]


class BatchCustomerItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: Optional[str] = None
    features: CustomerFeatures


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customers: list[BatchCustomerItem] = Field(..., min_length=1, max_length=5000)
    threshold: Optional[float] = Field(default=None, ge=0.01, le=0.99)
    call_cost: float = Field(default=DEFAULT_CALL_COST, ge=0.0, le=500.0)
    revenue_per_conversion: float = Field(default=DEFAULT_REVENUE_PER_CONVERSION, gt=0.0, le=10000.0)


class BatchLeadResult(BaseModel):
    rank: int
    customer_id: str
    probability: float
    probability_pct: float
    priority_tier: Literal["High", "Medium", "Low"]
    should_call: bool
    recommended_action: str
    expected_profit: float
    age: int
    job: str
    contact: str
    month: str
    poutcome: str
    campaign: int
    euribor3m: float


class BatchSummary(BaseModel):
    total_leads: int
    recommended_calls: int
    calls_saved: int
    calls_saved_pct: float
    expected_conversions_called: float
    expected_conversions_all: float
    expected_capture_pct: float
    estimated_cost: float
    estimated_revenue: float
    estimated_net_profit: float
    call_all_estimated_profit: float
    profit_uplift_vs_call_all: float
    threshold_used: float
    call_cost: float
    revenue_per_conversion: float
    tier_breakdown: dict[str, int]


class BatchPredictResponse(BaseModel):
    summary: BatchSummary
    warnings: list[str]
    predictions: list[BatchLeadResult]


class ROISimulateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_cost: float = Field(default=DEFAULT_CALL_COST, ge=0.5, le=200.0)
    revenue_per_conversion: float = Field(default=DEFAULT_REVENUE_PER_CONVERSION, ge=10.0, le=5000.0)
    threshold: Optional[float] = Field(default=None, ge=0.01, le=0.95)
    capacity_pct: float = Field(default=100.0, ge=5.0, le=100.0)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    champion_model_name: Optional[str]
    calibration_method: Optional[str]
    model_version: str
