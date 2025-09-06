from fastapi import FastAPI, Request, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from uvicorn import run as app_run
from pydantic import BaseModel, Field

# Importing constants and pipeline modules from the project
from src.constants import APP_HOST, APP_PORT
from src.pipline.prediction_pipeline import VehicleData, VehicleDataClassifier
from src.pipline.training_pipeline import TrainPipeline


# ---------------------------------------------------------
# Initialize FastAPI application
# ---------------------------------------------------------
app = FastAPI(
    title="Vehicle Insurance Prediction API",
    description="API for predicting vehicle insurance response",
    version="1.0.0"
)

# Mount the 'static' directory for serving static files (CSS, images, etc.)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Set up Jinja2 template engine for rendering HTML templates
templates = Jinja2Templates(directory="templates")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Allow all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# Pydantic Model for form input
# ---------------------------------------------------------
class DataForm(BaseModel):
    Gender: int = Field(1, description="Driver's gender (0 = Female, 1 = Male)", example=1)
    Age: int = Field(30, description="Age of the customer in years", example=35)
    Driving_License: int = Field(1, description="Valid driving license (0 = No, 1 = Yes)", example=1)
    Region_Code: float = Field(28.0, description="Residential region code", example=28.0)
    Previously_Insured: int = Field(0, description="Previously insured? (0 = No, 1 = Yes)", example=0)
    Annual_Premium: float = Field(30000.0, description="Yearly premium amount", example=30500.5)
    Policy_Sales_Channel: float = Field(26.0, description="Sales channel code", example=26.0)
    Vintage: int = Field(100, description="Number of days the customer has been with the company", example=150)
    Vehicle_Age_lt_1_Year: int = Field(0, description="Vehicle age < 1 year (0 = No, 1 = Yes)", example=0)
    Vehicle_Age_gt_2_Years: int = Field(1, description="Vehicle age > 2 years (0 = No, 1 = Yes)", example=1)
    Vehicle_Damage_Yes: int = Field(1, description="Previously reported vehicle damage? (0 = No, 1 = Yes)", example=1)


# ---------------------------------------------------------
# Routes
# ---------------------------------------------------------

@app.get("/", tags=["UI"])
async def index(request: Request):
    """
    Render the main HTML page with the input form.
    """
    return templates.TemplateResponse(
        "vehicledata.html",
        {"request": request, "context": "Rendering"}
    )


@app.get("/train", tags=["Model"])
async def trainRouteClient():
    """
    Train the ML pipeline.
    """
    try:
        train_pipeline = TrainPipeline()
        train_pipeline.run_pipeline()
        return Response("Training successful!!!")
    except Exception as e:
        return Response(f"Error Occurred! {e}")


@app.post("/", tags=["Prediction"])
async def predictRouteClient(
    request: Request,
    Gender: int = Form(...),
    Age: int = Form(...),
    Driving_License: int = Form(...),
    Region_Code: float = Form(...),
    Previously_Insured: int = Form(...),
    Annual_Premium: float = Form(...),
    Policy_Sales_Channel: float = Form(...),
    Vintage: int = Form(...),
    Vehicle_Age_lt_1_Year: int = Form(...),
    Vehicle_Age_gt_2_Years: int = Form(...),
    Vehicle_Damage_Yes: int = Form(...),
):
    """
    Receive form submission, process input, and return a prediction.
    """
    try:
        # Create DataForm object (validated)
        form = DataForm(
            Gender=Gender,
            Age=Age,
            Driving_License=Driving_License,
            Region_Code=Region_Code,
            Previously_Insured=Previously_Insured,
            Annual_Premium=Annual_Premium,
            Policy_Sales_Channel=Policy_Sales_Channel,
            Vintage=Vintage,
            Vehicle_Age_lt_1_Year=Vehicle_Age_lt_1_Year,
            Vehicle_Age_gt_2_Years=Vehicle_Age_gt_2_Years,
            Vehicle_Damage_Yes=Vehicle_Damage_Yes,
        )

        # Convert input to DataFrame for model
        vehicle_data = VehicleData(**form.dict())
        vehicle_df = vehicle_data.get_vehicle_input_data_frame()

        # Predict
        model_predictor = VehicleDataClassifier()
        value = model_predictor.predict(vehicle_df)[0]

        # Interpret prediction
        status = "Response-Yes" if value == 1 else "Response-No"

        # Render prediction result in HTML
        return templates.TemplateResponse(
            "vehicledata.html",
            {"request": request, "context": status},
        )

    except Exception as e:
        return {"status": False, "error": str(e)}


# ---------------------------------------------------------
# Main entry point
# ---------------------------------------------------------
if __name__ == "__main__":
    app_run(app, host=APP_HOST, port=APP_PORT)
