from pydantic import BaseModel, Field

class FlightPriceRequest(BaseModel):
    origin: str = Field(..., description="Origin city, e.g. 'Recife (PE)'")
    destination: str = Field(..., description="Destination city, e.g. 'Florianopolis (SC)'")
    flightType: str = Field(..., description="Flight type: firstClass, premium, economic")
    agency: str = Field(..., description="Agency name: Rainbow, CloudFy, FlyingDrops")
    distance: float = Field(..., gt=0, description="Flight distance")
    days_to_departure: int = Field(..., ge=1, le=45, description="Simulated booking lead time (1-45 days)")

class HotelRecommendRequest(BaseModel):
    user_id: int = Field(..., description="Valid user code (int)")

class ChurnScoreRequest(BaseModel):
    user_id: int = Field(..., description="Valid user code (int)")
    price_flight: float = Field(0.0, ge=0.0, description="Current flight price")
    total: float = Field(0.0, ge=0.0, description="Current hotel spend (total)")
    days: int = Field(0, ge=0, description="Current hotel stay duration (days)")
