"""
Pydantic v2 request/response schemas implementing the shared v1 contract
between YouTube Productivity Intelligence System and external desktop apps.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PersonalLabel = Literal["productive", "unproductive"]
PersonalDecision = Literal["productive", "unproductive", "uncertain"]
ContentCategory = Literal["technical_education", "other_educational", "entertainment"]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app_version: str
    schema_version: str
    general_model_loaded: bool
    general_model_version: str | None = None
    personal_model_version: str | None = None
    timestamp: str


class ClassifyRequest(BaseModel):
    video_id: str = Field(..., min_length=1, max_length=64)
    title: str = Field(..., min_length=1, max_length=300)
    description: str | None = Field(default="", max_length=5000)
    channel: str | None = Field(default="", max_length=200)
    video_url: str | None = Field(default="", max_length=500)


class ClassifyResponse(BaseModel):
    schema_version: str = "1.0"
    video_id: str
    content_class: int = Field(..., ge=0, le=2)
    content_category: ContentCategory
    confidence: float = Field(..., ge=0.0, le=1.0)
    class_probabilities: dict[str, float]
    personal_productivity: PersonalDecision
    decision_source: str
    needs_feedback: bool
    model_version: str
    personal_model_version: str | None = None
    reason: str | None = None
    timestamp: str


class WatchEventRequest(BaseModel):
    video_id: str = Field(..., min_length=1, max_length=64)
    session_id: str = Field(..., min_length=1, max_length=100)
    title: str = Field(..., min_length=1, max_length=300)
    channel: str | None = Field(default="", max_length=200)
    video_url: str | None = Field(default="", max_length=500)
    watch_seconds: int = Field(..., ge=0, le=86400)
    wall_seconds: int | None = Field(default=None, ge=0, le=86400)
    playback_state: Literal["playing", "paused", "ended", "hidden", "buffering"] = "playing"
    started_at: str | None = None
    ended_at: str | None = None


class WatchEventResponse(BaseModel):
    status: Literal["recorded", "duplicate_ignored"]
    event_id: str | None = None
    video_id: str
    session_id: str
    watch_seconds: int
    content_category: ContentCategory | None = None
    personal_productivity: PersonalDecision | None = None
    timestamp: str


class FeedbackRequest(BaseModel):
    video_id: str = Field(..., min_length=1, max_length=64)
    user_label: PersonalLabel
    title: str | None = Field(default="", max_length=300)
    predicted_label: PersonalDecision | None = None
    content_category: ContentCategory | None = None
    reason: str | None = Field(default="", max_length=500)


class FeedbackResponse(BaseModel):
    status: Literal["saved"]
    feedback_id: str
    video_id: str
    user_label: PersonalLabel
    label_source: Literal["user_confirmed"] = "user_confirmed"
    timestamp: str


class HistoryResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[dict]


class ReviewQueueResponse(BaseModel):
    total: int
    items: list[dict]


class DailyAnalyticsResponse(BaseModel):
    date: str
    total_active_seconds: int
    productive_seconds: int
    unproductive_seconds: int
    uncertain_seconds: int
    productive_percentage: float
    category_seconds: dict[str, int]
    unique_videos: int
    feedback_count_today: int
    correction_count_today: int


class ModelStatusResponse(BaseModel):
    schema_version: str = "1.0"
    general_model: dict
    personal_model: dict
    feedback_stats: dict
    policy_confidence_threshold: float


class RetrainRequest(BaseModel):
    force: bool = False
    reason: str | None = Field(default="manual_local_trigger", max_length=200)


class RollbackRequest(BaseModel):
    target_version: str | None = Field(default=None, max_length=64)
