import random
import bittensor as bt
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import requests
import os
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import asyncio
import aiohttp
from dotenv import load_dotenv

from st.sport_prediction_model import SportPredictionModel
from common.data import ProbabilityChoice
from st.models.soccer import SoccerPredictionModel


class FootballDataFetcher:
    """Handles all API interactions to fetch football data from football-data.org"""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "http://api.football-data.org/v4"
        self.headers = {'X-Auth-Token': api_key}
        self._team_id_cache = {}
        self._team_matches_cache = {}
        self._competition_cache = {}
        self._initialize_competitions()

    def _initialize_competitions(self):
        """Fetch and cache all available competitions"""
        try:
            url = f"{self.base_url}/competitions"
            response = requests.get(url, headers=self.headers, timeout=10)
            
            if response.status_code == 200:
                competitions = response.json().get('competitions', [])
                for comp in competitions:
                    comp_id = comp.get('id')
                    if comp_id:
                        self._competition_cache[comp_id] = {
                            'name': comp.get('name'),
                            'type': comp.get('type'),
                            'country': comp.get('area', {}).get('name')
                        }
            else:
                bt.logging.error(f"Failed to fetch competitions: {response.status_code}")
                
        except requests.exceptions.RequestException as e:
            bt.logging.error(f"Error initializing competitions: {str(e)}")

    def get_team_id(self, team_name: str) -> int:
        """Get team ID with comprehensive search across all competitions"""
        if team_name in self._team_id_cache:
            return self._team_id_cache[team_name]

        def normalize_team_name(name):
            """Normalize team name for better matching"""
            common_prefixes = [
                'fc', 'ac', 'sc', 'rs', 'fk', 'as', 'cd', 'cf', 'rc', 'real',
                'sociedade esportiva', 'clube', 'esporte clube', 'futebol clube',
                'associação', 'sport club', 'sporting', 'sports', 'athletic',
                'atletico', 'atlético', 'club', 'clubo', 'clube de', 'club de'
            ]
            name = name.lower().strip()
            for prefix in common_prefixes:
                name = name.replace(prefix, '').strip()
            return name

        search_name = normalize_team_name(team_name)
        
        # Search through MLS competition (ID 253 for MLS)
        mls_competition_id = 253
        try:
            url = f"{self.base_url}/competitions/{mls_competition_id}/teams"
            response = requests.get(url, headers=self.headers, timeout=10)
            
            if response.status_code == 200:
                teams = response.json().get('teams', [])
                
                for team in teams:
                    team_variations = [
                        normalize_team_name(team.get('name', '')),
                        normalize_team_name(team.get('shortName', '')),
                        team.get('tla', '').lower(),
                        normalize_team_name(team.get('name', '').split('FC')[0]),
                        normalize_team_name(team.get('name', '').split('AC')[0])
                    ]
                    
                    # Remove empty strings and duplicates
                    team_variations = list(set(var.strip() for var in team_variations if var))
                    
                    if any(search_name in variation or variation in search_name 
                          for variation in team_variations):
                        self._team_id_cache[team_name] = team['id']
                        return team['id']
            
        except requests.exceptions.RequestException as e:
            bt.logging.error(f"Error fetching MLS teams: {str(e)}")
                
        raise ValueError(f"MLS Team not found: {team_name}. Please check the team name and try again.")

    def get_team_matches(self, team_id: int, days: int = 90) -> List[Dict]:
        """Get recent matches from MLS"""
        cache_key = (team_id, days)
        if cache_key in self._team_matches_cache:
            return self._team_matches_cache[cache_key]

        from_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
        to_date = datetime.now().strftime('%Y-%m-%d')
        
        url = f"{self.base_url}/teams/{team_id}/matches"
        params = {
            'dateFrom': from_date,
            'dateTo': to_date,
            'status': 'FINISHED',
            'limit': 100
        }
        
        try:
            response = requests.get(url, headers=self.headers, params=params, timeout=10)
            if response.status_code == 200:
                matches = response.json().get('matches', [])
                
                # Filter for MLS matches only
                mls_matches = [
                    match for match in matches 
                    if match.get('competition', {}).get('id') == 253
                ]
                
                sorted_matches = sorted(mls_matches, key=lambda x: x.get('utcDate', ''), reverse=True)
                
                # Cache the result
                self._team_matches_cache[cache_key] = sorted_matches
                return sorted_matches
            else:
                raise Exception(f"API request failed with status {response.status_code}")
                
        except requests.exceptions.RequestException as e:
            bt.logging.error(f"Error fetching matches: {str(e)}")
            raise Exception(f"Error fetching matches: {str(e)}")


class AdvancedMetricsCalculator:
    """Calculate advanced football metrics for MLS"""
    
    @staticmethod
    def calculate_team_form(matches: List[Dict], team_name: str) -> Dict:
        """Calculate team form based on recent MLS matches"""
        form_data = {
            'results': [],
            'goals_scored': [],
            'goals_conceded': [],
        }
        
        for match in matches[:10]:  # Consider last 10 matches
            winner = match.get('score', {}).get('winner')
            is_home = match['homeTeam']['shortName'] == team_name
            
            if winner == 'DRAW':
                form_data['results'].append('D')
            elif winner == 'HOME_TEAM':
                form_data['results'].append('W' if is_home else 'L')
            elif winner == 'AWAY_TEAM':
                form_data['results'].append('W' if not is_home else 'L')
            
            score = match.get('score', {}).get('fullTime', {})
            if is_home:
                goals_scored = score.get('home', 0)
                goals_conceded = score.get('away', 0)
            else:
                goals_scored = score.get('away', 0)
                goals_conceded = score.get('home', 0)
                
            form_data['goals_scored'].append(goals_scored)
            form_data['goals_conceded'].append(goals_conceded)
        
        points_map = {'W': 3, 'D': 1, 'L': 0}
        form_points = sum(points_map[result] for result in form_data['results'])
        
        return {
            'form_trend': ''.join(form_data['results']),
            'avg_goals_scored': np.mean(form_data['goals_scored']) if form_data['goals_scored'] else 0,
            'avg_goals_conceded': np.mean(form_data['goals_conceded']) if form_data['goals_conceded'] else 0,
            'form_points': form_points,
            'win_rate': form_data['results'].count('W') / len(form_data['results']) * 100 if form_data['results'] else 0
        }


class MLSAdvancedPredictor:
    """Advanced MLS prediction using machine learning"""
    
    def __init__(self, data_fetcher: FootballDataFetcher):
        self.data_fetcher = data_fetcher
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.metrics_calculator = AdvancedMetricsCalculator()
        self.is_fitted = False

    def create_match_dataset(self, matches: List[Dict], team_name: str) -> Tuple[pd.DataFrame, pd.Series]:
        """Transform match data into a structured dataset for machine learning"""
        features = []
        labels = []
        
        # Process MLS matches
        mls_matches = [
            match for match in matches 
            if match.get('competition', {}).get('id') == 253
            and match.get('status') == 'FINISHED'
        ]
        mls_matches.sort(key=lambda x: x['utcDate'], reverse=True)
        
        for i in range(len(mls_matches) - 1):
            current_match = mls_matches[i]
            next_match = mls_matches[i+1]
            
            is_home = current_match['homeTeam']['shortName'] == team_name
            opponent_name = current_match['awayTeam']['shortName'] if is_home else current_match['homeTeam']['shortName']
            
            # Calculate recent form
            recent_matches = mls_matches[i:i+10]
            form_data = self.metrics_calculator.calculate_team_form(recent_matches, team_name)
            opponent_form_data = self.metrics_calculator.calculate_team_form(recent_matches, opponent_name)

            feature = {
                'recent_goals_scored': form_data['avg_goals_scored'],
                'recent_goals_conceded': form_data['avg_goals_conceded'],
                'form_points': form_data['form_points'],
                'win_rate': form_data['win_rate'],
                'opponent_recent_goals_scored': opponent_form_data['avg_goals_scored'],
                'opponent_recent_goals_conceded': opponent_form_data['avg_goals_conceded'],
                'opponent_form_points': opponent_form_data['form_points'],
                'opponent_win_rate': opponent_form_data['win_rate']
            }
              
            # Determine match outcome for next match
            next_winner = next_match.get('score', {}).get('winner')
            if next_winner == 'DRAW':
                label = 0  # Draw
            elif next_winner == 'HOME_TEAM':
                label = 1 if is_home else -1  # Home win or Away loss
            elif next_winner == 'AWAY_TEAM':
                label = -1 if is_home else 1  # Away win or Home loss
            else:
                continue  # Skip if no result
            
            features.append(list(feature.values()))
            labels.append(label)
        
        return pd.DataFrame(features), pd.Series(labels)

    def train_model(self, home_team: str, away_team: str):
        """Train the prediction model with historical data"""
        try:
            # Get team IDs
            home_id = self.data_fetcher.get_team_id(home_team)
            away_id = self.data_fetcher.get_team_id(away_team)
            
            # Get match data
            home_matches = self.data_fetcher.get_team_matches(home_id, days=365)
            away_matches = self.data_fetcher.get_team_matches(away_id, days=365)
            
            # Create datasets
            home_features, home_labels = self.create_match_dataset(home_matches, home_team)
            away_features, away_labels = self.create_match_dataset(away_matches, away_team)
            
            # Combine data
            X = pd.concat([home_features, away_features], ignore_index=True)
            y = pd.concat([home_labels, away_labels], ignore_index=True)
            
            if len(X) == 0:
                bt.logging.warning("No training data available")
                return False
            
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            
            # Train model
            self.model.fit(X_scaled, y)
            self.is_fitted = True
            
            return True
            
        except Exception as e:
            bt.logging.error(f"Error training model: {str(e)}")
            return False

    def predict_match(self, home_team: str, away_team: str) -> Dict:
        """Make match prediction using trained model"""
        try:
            if not self.is_fitted:
                if not self.train_model(home_team, away_team):
                    return None
            
            # Get recent form data
            home_id = self.data_fetcher.get_team_id(home_team)
            away_id = self.data_fetcher.get_team_id(away_team)
            
            home_matches = self.data_fetcher.get_team_matches(home_id, days=120)
            away_matches = self.data_fetcher.get_team_matches(away_id, days=120)
            
            home_form = self.metrics_calculator.calculate_team_form(home_matches, home_team)
            away_form = self.metrics_calculator.calculate_team_form(away_matches, away_team)
            
            # Prepare input features
            input_features = [
                home_form['avg_goals_scored'],
                home_form['avg_goals_conceded'],
                home_form['form_points'],
                home_form['win_rate'],
                away_form['avg_goals_scored'],
                away_form['avg_goals_conceded'],
                away_form['form_points'],
                away_form['win_rate']
            ]
            
            # Scale and predict
            input_scaled = self.scaler.transform([input_features])
            prediction = self.model.predict(input_scaled)[0]
            probabilities = self.model.predict_proba(input_scaled)[0]
            
            # Map probabilities to outcomes
            prob_mapping = {}
            classes = self.model.classes_
            for i, cls in enumerate(classes):
                if cls == -1:
                    prob_mapping['away_win'] = probabilities[i]
                elif cls == 0:
                    prob_mapping['draw'] = probabilities[i]
                elif cls == 1:
                    prob_mapping['home_win'] = probabilities[i]
            
            return {
                'home_win_prob': prob_mapping.get('home_win', 0.33) * 100,
                'draw_prob': prob_mapping.get('draw', 0.33) * 100,
                'away_win_prob': prob_mapping.get('away_win', 0.33) * 100,
                'prediction': prediction,
                'home_form': home_form,
                'away_form': away_form
            }
            
        except Exception as e:
            bt.logging.error(f"Error making prediction: {str(e)}")
            return None


class MLSSoccerPredictionModel(SoccerPredictionModel):
    def __init__(self, prediction):
        super().__init__(prediction)
        # Load environment variables
        load_dotenv(dotenv_path='neurons/miner.env')
        self.football_api_key = os.getenv("FOOTBALL_DATA_API_KEY")
        
        if self.football_api_key:
            self.data_fetcher = FootballDataFetcher(self.football_api_key)
            self.advanced_predictor = MLSAdvancedPredictor(self.data_fetcher)
        else:
            bt.logging.warning("FOOTBALL_DATA_API_KEY not found in environment variables")
            self.data_fetcher = None
            self.advanced_predictor = None

    async def make_prediction(self):
        bt.logging.info("Predicting MLS soccer match...")

        # Try advanced prediction first
        if self.advanced_predictor and self.data_fetcher:
            try:
                prediction_result = self.advanced_predictor.predict_match(
                    self.prediction.homeTeamName,
                    self.prediction.awayTeamName
                )
                
                if prediction_result:
                    # Set prediction based on highest probability
                    home_prob = prediction_result['home_win_prob'] / 100
                    draw_prob = prediction_result['draw_prob'] / 100
                    away_prob = prediction_result['away_win_prob'] / 100
                    
                    max_prob = max(home_prob, draw_prob, away_prob)
                    
                    if max_prob == home_prob:
                        self.prediction.probabilityChoice = ProbabilityChoice.HOMETEAM
                    elif max_prob == draw_prob:
                        self.prediction.probabilityChoice = ProbabilityChoice.DRAW
                    else:
                        self.prediction.probabilityChoice = ProbabilityChoice.AWAYTEAM
                    
                    self.prediction.probability = max_prob
                    
                    bt.logging.info(f"Advanced MLS prediction: {self.prediction.probabilityChoice} with probability {self.prediction.probability:.3f}")
                    return
                    
            except Exception as e:
                bt.logging.error(f"Advanced prediction failed: {str(e)}")
                bt.logging.info("Falling back to default prediction")

        # Fallback to default prediction
        self.set_default_probability(canTie=True)
        bt.logging.info(f"Default MLS prediction: {self.prediction.probabilityChoice} with probability {self.prediction.probability:.3f}")
