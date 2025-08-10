#!/usr/bin/env python3
"""
Test script for the updated MLS prediction model.
This script tests the integration of football-predictor logic into sportstensor MLS model.
"""

import os
import sys
import asyncio
from datetime import datetime
from dotenv import load_dotenv

# Add the project root to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from common.data import MatchPrediction, Sport, League
from st.models.soccer_mls import MLSSoccerPredictionModel

async def test_mls_prediction():
    """Test the MLS prediction functionality"""
    print("🚀 Testing MLS Soccer Prediction Model")
    print("=" * 50)
    
    # Create a sample match prediction
    sample_prediction = MatchPrediction(
        matchId="test_mls_match_001",
        matchDate=datetime.now(),
        sport=Sport.SOCCER,
        league=League.MLS,
        homeTeamName="Los Angeles FC",
        awayTeamName="Seattle Sounders FC",
        homeTeamScore=None,
        awayTeamScore=None
    )
    
    print(f"🏟️  Test Match: {sample_prediction.homeTeamName} vs {sample_prediction.awayTeamName}")
    print(f"📅  Date: {sample_prediction.matchDate.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🏆  League: {sample_prediction.league.value}")
    print()
    
    # Initialize the prediction model
    try:
        mls_model = MLSSoccerPredictionModel(sample_prediction)
        print("✅ MLS model initialized successfully")
        
        # Check if API key is configured
        if mls_model.football_api_key:
            print("✅ Football Data API key found")
            print("🔄 Making advanced prediction with ML model...")
        else:
            print("⚠️  Football Data API key not found - will use default prediction")
            print("ℹ️  To enable advanced predictions, add FOOTBALL_DATA_API_KEY to neurons/miner.env")
        
        print()
        
        # Make prediction
        await mls_model.make_prediction()
        
        # Display results
        print("📊 PREDICTION RESULTS")
        print("-" * 30)
        print(f"Predicted Winner: {sample_prediction.probabilityChoice.name}")
        print(f"Confidence: {sample_prediction.probability:.3f} ({sample_prediction.probability*100:.1f}%)")
        
        # Categorize confidence level
        confidence_level = "Low"
        if sample_prediction.probability > 0.6:
            confidence_level = "High"
        elif sample_prediction.probability > 0.4:
            confidence_level = "Medium"
        
        print(f"Confidence Level: {confidence_level}")
        print()
        
        # Test with different team names to verify functionality
        print("🔄 Testing with additional team combinations...")
        
        test_teams = [
            ("Inter Miami CF", "Atlanta United FC"),
            ("Portland Timbers", "Real Salt Lake"),
            ("New York City FC", "Toronto FC")
        ]
        
        for home_team, away_team in test_teams:
            test_prediction = MatchPrediction(
                matchId=f"test_mls_match_{home_team}_{away_team}",
                matchDate=datetime.now(),
                sport=Sport.SOCCER,
                league=League.MLS,
                homeTeamName=home_team,
                awayTeamName=away_team,
                homeTeamScore=None,
                awayTeamScore=None
            )
            
            test_model = MLSSoccerPredictionModel(test_prediction)
            await test_model.make_prediction()
            
            print(f"  {home_team} vs {away_team}")
            print(f"    → {test_prediction.probabilityChoice.name} ({test_prediction.probability:.3f})")
        
        print()
        print("✅ All tests completed successfully!")
        print("🎯 MLS prediction model is ready for mining!")
        
    except Exception as e:
        print(f"❌ Error during testing: {str(e)}")
        print(f"📋 Error type: {type(e).__name__}")
        import traceback
        print("📊 Full traceback:")
        traceback.print_exc()
        return False
    
    return True

def print_setup_instructions():
    """Print setup instructions for the user"""
    print()
    print("📋 SETUP INSTRUCTIONS")
    print("=" * 50)
    print("1. Install dependencies:")
    print("   pip install -r requirements.txt")
    print()
    print("2. Configure environment variables:")
    print("   - Copy neurons/example.miner.env to neurons/miner.env")
    print("   - Get a free API key from https://www.football-data.org/")
    print("   - Add your API key to FOOTBALL_DATA_API_KEY in neurons/miner.env")
    print()
    print("3. Add MLS to your league commitments:")
    print("   - Update LEAGUE_COMMITMENTS in neurons/miner.env to include MLS")
    print("   - Example: LEAGUE_COMMITMENTS=NFL,MLB,EPL,MLS")
    print()
    print("4. Start mining:")
    print("   python neurons/miner.py")
    print()

if __name__ == "__main__":
    print("🏈⚽ SportsTensor MLS Integration Test")
    print("=" * 60)
    
    # Load environment variables
    env_path = "neurons/miner.env"
    if os.path.exists(env_path):
        load_dotenv(dotenv_path=env_path)
        print(f"✅ Loaded environment from {env_path}")
    else:
        print(f"⚠️  Environment file not found: {env_path}")
        print("ℹ️  Using example.miner.env as reference...")
        load_dotenv(dotenv_path="neurons/example.miner.env")
    
    print()
    
    # Run the test
    try:
        success = asyncio.run(test_mls_prediction())
        
        if success:
            print_setup_instructions()
        else:
            print("❌ Test failed. Please check the error messages above.")
            
    except KeyboardInterrupt:
        print("\n🛑 Test interrupted by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {str(e)}")
        import traceback
        traceback.print_exc()
