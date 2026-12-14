"""Request / response formats for the API (Pydantic checks the input types)."""

from typing import Literal, Optional

from pydantic import BaseModel, Field

YesNo = Literal["yes", "no"]
Job = Literal["teacher", "health", "services", "at_home", "other"]


class StudentFeatures(BaseModel):
    school: Literal["GP", "MS"] = "GP"
    sex: Literal["F", "M"]
    age: int = Field(ge=15, le=22)
    address: Literal["U", "R"] = "U"
    famsize: Literal["GT3", "LE3"] = "GT3"
    Pstatus: Literal["T", "A"] = "T"
    Medu: int = Field(ge=0, le=4)
    Fedu: int = Field(ge=0, le=4)
    Mjob: Job = "other"
    Fjob: Job = "other"
    reason: Literal["home", "reputation", "course", "other"] = "course"
    guardian: Literal["mother", "father", "other"] = "mother"
    traveltime: int = Field(1, ge=1, le=4)
    studytime: int = Field(ge=1, le=4)
    failures: int = Field(ge=0, le=4)
    schoolsup: YesNo = "no"
    famsup: YesNo = "yes"
    paid: YesNo = "no"
    activities: YesNo = "no"
    nursery: YesNo = "yes"
    higher: YesNo = "yes"
    internet: YesNo = "yes"
    romantic: YesNo = "no"
    famrel: int = Field(4, ge=1, le=5)
    freetime: int = Field(3, ge=1, le=5)
    goout: int = Field(3, ge=1, le=5)
    Dalc: int = Field(1, ge=1, le=5)
    Walc: int = Field(1, ge=1, le=5)
    health: int = Field(3, ge=1, le=5)
    absences: int = Field(ge=0, le=93)
    G1: Optional[int] = Field(None, ge=0, le=20)
    G2: Optional[int] = Field(None, ge=0, le=20)


class Prediction(BaseModel):
    predicted_grade: float
    pass_prediction: bool
    risk_level: Literal["low", "medium", "high"]
    model_version: str
