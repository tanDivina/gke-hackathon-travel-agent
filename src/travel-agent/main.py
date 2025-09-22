import os
import json
import requests
from google import genai
from flask import Flask, request, jsonify

# Initialize the Flask app
app = Flask(__name__)

# --- Configure the Gemini Client ---
# Create client instance with API key from environment
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

def extract_json_from_response(text):
    """Extract JSON from response, handling markdown code blocks"""
    # Remove markdown code blocks if present
    if text.strip().startswith('```'):
        # Find the content between ```json and ```
        lines = text.strip().split('\n')
        # Remove first line (```json or ```) and last line (```)
        if lines[0].startswith('```'):
            lines = lines[1:]
        if lines[-1] == '```':
            lines = lines[:-1]
        text = '\n'.join(lines)
    return text.strip()

# --- Your Two Perfected Prompts ---
FINANCIAL_ANALYST_PROMPT = """
You are a helpful and conservative financial analyst AI.
Your goal is to determine a user's realistic monthly savings potential.
Analyze the following JSON data which contains a user's recent transactions and current balance.
The user's paycheck is the main source of income.
Based on their spending habits, calculate their estimated monthly savings potential.

IMPORTANT: Respond ONLY with a valid JSON object.
The JSON object must have this exact structure:
{
  "monthly_savings_potential": <number>,
  "top_spending_categories": ["<category1>", "<category2>", "<category3>"],
  "analysis_summary": "<a brief one-sentence summary>"
}
"""

TRAVEL_PLANNER_PROMPT_TEMPLATE = """
You are a creative and practical AI travel planner. A user wants to go on their dream trip: "{trip_dream}"

A financial analyst has determined their realistic monthly savings potential is ${savings_potential}.

Your task is to:
1.  Create a realistic, itemized budget for this specific trip (including flights, lodging, food, and activities like national park tours and a chocolate farm visit).
2.  Calculate how many months the user needs to save up to afford this trip. Round up to the nearest whole number of months.

IMPORTANT: Respond ONLY with a valid JSON object.
The JSON object must have this exact structure:
{{
  "trip_destination": "Costa Rica",
  "trip_duration_days": 10,
  "estimated_total_cost": <number>,
  "months_to_save": <number>,
  "budget_breakdown": {{
    "flights": <number>,
    "lodging": <number>,
    "food_and_drink": <number>,
    "activities": <number>
  }},
  "planner_summary": "<a brief, encouraging summary of the plan>"
}}
"""

# Test endpoint to debug
@app.route("/test", methods=['GET'])
def test():
    return jsonify({"status": "ok", "message": "Travel agent service is running"})

# --- Define Your API Endpoint ---
@app.route("/plan-trip", methods=['POST'])
def plan_trip():
    """
    The main API endpoint for the travel agent.
    It receives transaction data and a trip dream, and returns a full plan.
    """
    
    try:
        # 1. Get live data from the real Bank of Anthos services
        print("Agent: Getting live data from Bank of Anthos...")

        # Get the user's auth token from the incoming request headers
        auth_token = request.headers.get('Authorization')
        if not auth_token:
            return jsonify({"error": "Authorization token is missing"}), 401
        headers = {'Authorization': auth_token}
         
        # Call the other microservices by their Kubernetes service name
        try:
            balance_response = requests.get('http://balancereader:8080/balancereader', headers=headers, timeout=5)
            balance_response.raise_for_status() # Raises an error if the call fails

            history_response = requests.get('http://transactionhistory:8080/transactionhistory', headers=headers, timeout=5)
            history_response.raise_for_status()

            # Combine the data into the format your AI expects
            transaction_data = {
                "current_balance": balance_response.json()['balance'],
                "transactions": history_response.json()['transactions']
            }
        except requests.exceptions.RequestException as e:
            print(f"Error calling other services: {e}")
            return jsonify({"error": "Failed to fetch account data from other services"}), 500
        
        user_dream = "a 10-day trip to Costa Rica to see wildlife and visit a chocolate farm."

        # --- AI Task 1: Financial Analysis ---
        print("Agent: Starting financial analysis...")
        first_prompt = FINANCIAL_ANALYST_PROMPT + "\n\n" + json.dumps(transaction_data)
        
        # Use the simpler format - just pass the prompt as string
        response1 = client.models.generate_content(
            model='gemini-2.0-flash-lite',
            contents=first_prompt
        )
        
        # Extract JSON from response, handling markdown
        response_text = extract_json_from_response(response1.text)
        print(f"Financial analysis response (cleaned): {response_text}")
        
        # Parse the JSON response
        analyst_result_json = json.loads(response_text)
        savings_potential = analyst_result_json['monthly_savings_potential']
        print(f"Agent: Determined savings potential of ${savings_potential}")

        # --- AI Task 2: Travel Planning ---
        print("Agent: Starting travel planning...")
        second_prompt = TRAVEL_PLANNER_PROMPT_TEMPLATE.format(
            trip_dream=user_dream, 
            savings_potential=savings_potential
        )
        
        print(f"Travel planning prompt: {second_prompt[:200]}...")
        
        # Generate the travel plan
        response2 = client.models.generate_content(
            model='gemini-2.0-flash-lite',
            contents=second_prompt
        )
        
        # Extract JSON from response, handling markdown
        print(f"Raw travel plan response: {response2.text}")
        response_text2 = extract_json_from_response(response2.text)
        print(f"Cleaned travel plan response: {response_text2}")
        
        travel_plan_json = json.loads(response_text2)
        print(f"Successfully parsed travel plan")
        
        return jsonify(travel_plan_json)
        
    except Exception as e:
        print(f"Error in plan_trip: {e}")
        print(f"Error type: {type(e)}")
        import traceback
        traceback.print_exc()
        
        # Return debugging info
        debug_info = {
            "error": str(e),
            "type": str(type(e)),
            "stage": "unknown"
        }
        
        if 'analyst_result_json' in locals():
            debug_info["stage"] = "travel_planning"
            debug_info["financial_analysis_worked"] = True
            debug_info["savings_potential"] = savings_potential
            
            if 'response2' in locals():
                debug_info["raw_travel_response"] = response2.text[:500] + "..." if len(response2.text) > 500 else response2.text
            if 'response_text2' in locals():
                debug_info["cleaned_travel_response"] = response_text2[:500] + "..." if len(response_text2) > 500 else response_text2
        else:
            debug_info["stage"] = "financial_analysis"
            debug_info["financial_analysis_worked"] = False
        
        return jsonify(debug_info), 500

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=int(os.environ.get('PORT', 8080)))
