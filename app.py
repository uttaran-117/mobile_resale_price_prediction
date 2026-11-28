from flask import Flask,jsonify,request,render_template
import joblib
import pandas as pd
app=Flask(__name__)

model=joblib.load('/Users/uttarankanungo/Desktop/mobile_data_model/models/model.pkl')
pipeline=joblib.load('/Users/uttarankanungo/Desktop/mobile_data_model/models/pipeline.pkl')

@app.route('/',methods=['GET','POST'])
def predict():
    prediction=None
    if request.method=='POST':
        data = {
    "brand": [request.form["brand"]],
    "model": [request.form["model"]],
    "release_year": [int(request.form["release_year"])],
    "ram_gb": [int(request.form["ram_gb"])],
    "storage_gb": [int(request.form["storage_gb"])],
    "screen_size_inches": [float(request.form["screen_size_inches"])],
    "battery_capacity": [int(request.form["battery_capacity"])],
    "processor_score": [int(request.form["processor_score"])],
    "camera_score": [int(request.form["camera_score"])],
    "os_type": [request.form["os_type"]],
    "has_5g": [int(request.form["has_5g"])],
    "original_price": [float(request.form["original_price"])],
    "purchase_year": [int(request.form["purchase_year"])],
    "age_months": [int(request.form["age_months"])],
    "usage_hours_per_day": [float(request.form["usage_hours_per_day"])],
    "condition": [request.form["condition"]],
    "battery_health": [int(request.form["battery_health"])],
    "screen_cracked": [int(request.form["screen_cracked"])],
    "body_damage": [int(request.form["body_damage"])],
    "repair_history": [int(request.form["repair_history"])],
    "water_damage": [int(request.form["water_damage"])],
    "city_tier": [request.form["city_tier"]],
    "seller_type": [request.form["seller_type"]],
    "warranty_remaining_months": [int(request.form["warranty_remaining_months"])],
    "box_available": [int(request.form["box_available"])],
    "charger_available": [int(request.form["charger_available"])],
    "market_demand_score": [int(request.form["market_demand_score"])]
}

        df=pd.DataFrame(data)
        transformed=pipeline.transform(df)
        prediction=round(model.predict(transformed)[0],2)#[0],round(,2)-->extract 1st value from numpy array,upto 2 decimal place
    

    return render_template("index.html",prediction=prediction)


app.run(debug=True)



