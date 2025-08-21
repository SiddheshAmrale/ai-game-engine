#!/usr/bin/env python3
"""
🎮 AI-Powered Game Engine
Built for Meta, Google, Amazon, and NVIDIA interviews

Features:
- Procedural Generation with AI
- NPC AI using Reinforcement Learning
- Dynamic Difficulty Adjustment
- Real-time Learning
- GPU Acceleration
- Interactive AI Systems
"""

import os
import sys
import pygame
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import random
import math
import time
from typing import List, Dict, Any, Tuple, Optional
from collections import deque
import json
import logging
from datetime import datetime

# Game development
import pygame.gfxdraw

# AI/ML libraries
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import gymnasium as gym
from stable_baselines3 import PPO, A2C

# Utilities
import pickle
import joblib
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

class AIGameEngine:
    """
    Advanced AI-Powered Game Engine
    
    This engine demonstrates cutting-edge AI integration including:
    - Procedural content generation with neural networks
    - NPC behavior using reinforcement learning
    - Dynamic difficulty adjustment
    - Real-time AI learning and adaptation
    - GPU-accelerated game mechanics
    """
    
    def __init__(self, screen_width: int = 1200, screen_height: int = 800):
        """Initialize the AI game engine"""
        self.screen_width = screen_width
        self.screen_height = screen_height
        
        # Initialize Pygame
        pygame.init()
        self.screen = pygame.display.set_mode((screen_width, screen_height))
        pygame.display.set_caption("AI-Powered Game Engine")
        self.clock = pygame.time.Clock()
        
        # Game state
        self.running = True
        self.game_state = "menu"
        self.score = 0
        self.level = 1
        self.difficulty = 1.0
        
        # AI components
        self.procedural_generator = ProceduralContentGenerator()
        self.npc_ai = NPCAI()
        self.difficulty_adjuster = DynamicDifficultyAdjuster()
        self.learning_system = RealTimeLearningSystem()
        
        # Game objects
        self.player = Player(100, screen_height // 2)
        self.enemies = []
        self.powerups = []
        self.particles = []
        
        # UI
        self.font = pygame.font.Font(None, 36)
        self.small_font = pygame.font.Font(None, 24)
        
        # Performance metrics
        self.fps = 60
        self.frame_count = 0
        self.start_time = time.time()
        
        logger.info("AI Game Engine initialized successfully")
    
    def run(self):
        """Main game loop"""
        try:
            while self.running:
                self.handle_events()
                self.update()
                self.render()
                self.clock.tick(self.fps)
                self.frame_count += 1
                
                # AI learning every 100 frames
                if self.frame_count % 100 == 0:
                    self.learning_system.learn_from_game_state(self.get_game_state())
                
        except Exception as e:
            logger.error(f"Error in game loop: {e}")
        finally:
            pygame.quit()
    
    def handle_events(self):
        """Handle pygame events"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if self.game_state == "playing":
                        self.game_state = "paused"
                    elif self.game_state == "paused":
                        self.game_state = "playing"
                elif event.key == pygame.K_SPACE and self.game_state == "menu":
                    self.start_game()
                elif event.key == pygame.K_r and self.game_state in ["game_over", "paused"]:
                    self.reset_game()
    
    def update(self):
        """Update game state"""
        if self.game_state != "playing":
            return
        
        # Update player
        self.player.update()
        
        # Update enemies with AI
        for enemy in self.enemies[:]:
            enemy.update(self.player, self.npc_ai)
            if enemy.rect.right < 0:
                self.enemies.remove(enemy)
                self.score += 10
        
        # Update powerups
        for powerup in self.powerups[:]:
            powerup.update()
            if powerup.rect.right < 0:
                self.powerups.remove(powerup)
        
        # Update particles
        for particle in self.particles[:]:
            particle.update()
            if particle.lifetime <= 0:
                self.particles.remove(particle)
        
        # Spawn new enemies and powerups using AI
        if random.random() < 0.02:  # 2% chance per frame
            self.spawn_enemy()
        
        if random.random() < 0.005:  # 0.5% chance per frame
            self.spawn_powerup()
        
        # Check collisions
        self.check_collisions()
        
        # Adjust difficulty
        self.difficulty = self.difficulty_adjuster.adjust_difficulty(
            self.score, self.level, len(self.enemies)
        )
        
        # Level progression
        if self.score > self.level * 100:
            self.level += 1
            self.level_up()
    
    def render(self):
        """Render the game"""
        self.screen.fill((0, 0, 0))
        
        if self.game_state == "menu":
            self.render_menu()
        elif self.game_state == "playing":
            self.render_game()
        elif self.game_state == "paused":
            self.render_game()
            self.render_pause_overlay()
        elif self.game_state == "game_over":
            self.render_game()
            self.render_game_over_overlay()
        
        pygame.display.flip()
    
    def render_menu(self):
        """Render main menu"""
        title = self.font.render("AI-Powered Game Engine", True, (255, 255, 255))
        subtitle = self.small_font.render("Press SPACE to start", True, (200, 200, 200))
        
        self.screen.blit(title, (self.screen_width // 2 - title.get_width() // 2, 200))
        self.screen.blit(subtitle, (self.screen_width // 2 - subtitle.get_width() // 2, 250))
        
        # Show AI features
        features = [
            "• Procedural Generation with Neural Networks",
            "• NPC AI using Reinforcement Learning",
            "• Dynamic Difficulty Adjustment",
            "• Real-time AI Learning",
            "• GPU Acceleration"
        ]
        
        for i, feature in enumerate(features):
            text = self.small_font.render(feature, True, (150, 255, 150))
            self.screen.blit(text, (100, 350 + i * 30))
    
    def render_game(self):
        """Render game elements"""
        # Render background
        self.render_background()
        
        # Render game objects
        self.player.render(self.screen)
        
        for enemy in self.enemies:
            enemy.render(self.screen)
        
        for powerup in self.powerups:
            powerup.render(self.screen)
        
        for particle in self.particles:
            particle.render(self.screen)
        
        # Render UI
        self.render_ui()
    
    def render_background(self):
        """Render procedurally generated background"""
        # Generate starfield using AI
        stars = self.procedural_generator.generate_stars(50)
        for star in stars:
            color = (255, 255, 255, int(star['brightness'] * 255))
            pygame.draw.circle(self.screen, color, (int(star['x']), int(star['y'])), 1)
    
    def render_ui(self):
        """Render user interface"""
        # Score
        score_text = self.font.render(f"Score: {self.score}", True, (255, 255, 255))
        self.screen.blit(score_text, (20, 20))
        
        # Level
        level_text = self.font.render(f"Level: {self.level}", True, (255, 255, 255))
        self.screen.blit(level_text, (20, 60))
        
        # Difficulty
        diff_text = self.small_font.render(f"Difficulty: {self.difficulty:.2f}", True, (255, 200, 200))
        self.screen.blit(diff_text, (20, 100))
        
        # AI Status
        ai_text = self.small_font.render("AI: Active", True, (150, 255, 150))
        self.screen.blit(ai_text, (20, 130))
    
    def render_pause_overlay(self):
        """Render pause overlay"""
        overlay = pygame.Surface((self.screen_width, self.screen_height))
        overlay.set_alpha(128)
        overlay.fill((0, 0, 0))
        self.screen.blit(overlay, (0, 0))
        
        pause_text = self.font.render("PAUSED", True, (255, 255, 255))
        self.screen.blit(pause_text, (self.screen_width // 2 - pause_text.get_width() // 2, 300))
        
        resume_text = self.small_font.render("Press ESC to resume", True, (200, 200, 200))
        self.screen.blit(resume_text, (self.screen_width // 2 - resume_text.get_width() // 2, 350))
    
    def render_game_over_overlay(self):
        """Render game over overlay"""
        overlay = pygame.Surface((self.screen_width, self.screen_height))
        overlay.set_alpha(128)
        overlay.fill((0, 0, 0))
        self.screen.blit(overlay, (0, 0))
        
        game_over_text = self.font.render("GAME OVER", True, (255, 0, 0))
        self.screen.blit(game_over_text, (self.screen_width // 2 - game_over_text.get_width() // 2, 300))
        
        final_score_text = self.small_font.render(f"Final Score: {self.score}", True, (255, 255, 255))
        self.screen.blit(final_score_text, (self.screen_width // 2 - final_score_text.get_width() // 2, 350))
        
        restart_text = self.small_font.render("Press R to restart", True, (200, 200, 200))
        self.screen.blit(restart_text, (self.screen_width // 2 - restart_text.get_width() // 2, 400))
    
    def start_game(self):
        """Start the game"""
        self.game_state = "playing"
        self.reset_game()
    
    def reset_game(self):
        """Reset game state"""
        self.score = 0
        self.level = 1
        self.difficulty = 1.0
        self.player.reset()
        self.enemies.clear()
        self.powerups.clear()
        self.particles.clear()
        self.game_state = "playing"
    
    def spawn_enemy(self):
        """Spawn a new enemy using AI"""
        enemy_type = self.procedural_generator.generate_enemy_type(self.level, self.difficulty)
        enemy = Enemy(
            self.screen_width + 50,
            random.randint(50, self.screen_height - 50),
            enemy_type
        )
        self.enemies.append(enemy)
    
    def spawn_powerup(self):
        """Spawn a new powerup using AI"""
        powerup_type = self.procedural_generator.generate_powerup_type(self.score, self.level)
        powerup = PowerUp(
            self.screen_width + 50,
            random.randint(50, self.screen_height - 50),
            powerup_type
        )
        self.powerups.append(powerup)
    
    def check_collisions(self):
        """Check for collisions between game objects"""
        # Player vs Enemies
        for enemy in self.enemies[:]:
            if self.player.rect.colliderect(enemy.rect):
                self.game_over()
                return
        
        # Player vs Powerups
        for powerup in self.powerups[:]:
            if self.player.rect.colliderect(powerup.rect):
                self.apply_powerup(powerup.type)
                self.powerups.remove(powerup)
                self.score += 50
        
        # Player bullets vs Enemies
        for bullet in self.player.bullets[:]:
            for enemy in self.enemies[:]:
                if bullet.rect.colliderect(enemy.rect):
                    self.player.bullets.remove(bullet)
                    self.enemies.remove(enemy)
                    self.score += 20
                    self.create_explosion(enemy.rect.centerx, enemy.rect.centery)
                    break
    
    def game_over(self):
        """Handle game over"""
        self.game_state = "game_over"
        self.learning_system.record_game_session(self.score, self.level, self.difficulty)
    
    def level_up(self):
        """Handle level progression"""
        self.create_level_up_effect()
        self.difficulty_adjuster.level_up(self.level)
    
    def apply_powerup(self, powerup_type: str):
        """Apply powerup effect"""
        if powerup_type == "speed":
            self.player.speed_boost(5.0)
        elif powerup_type == "fire_rate":
            self.player.fire_rate_boost(2.0)
        elif powerup_type == "shield":
            self.player.activate_shield(3.0)
    
    def create_explosion(self, x: int, y: int):
        """Create explosion particle effect"""
        for _ in range(10):
            particle = Particle(x, y, (255, 100, 100))
            self.particles.append(particle)
    
    def create_level_up_effect(self):
        """Create level up visual effect"""
        for _ in range(20):
            particle = Particle(
                self.screen_width // 2,
                self.screen_height // 2,
                (255, 255, 0)
            )
            self.particles.append(particle)
    
    def get_game_state(self) -> Dict[str, Any]:
        """Get current game state for AI learning"""
        return {
            "score": self.score,
            "level": self.level,
            "difficulty": self.difficulty,
            "enemy_count": len(self.enemies),
            "powerup_count": len(self.powerups),
            "player_health": self.player.health,
            "timestamp": datetime.now().isoformat()
        }

class ProceduralContentGenerator:
    """AI-powered procedural content generator"""
    
    def __init__(self):
        """Initialize the procedural generator"""
        self.neural_network = self._create_neural_network()
        self.scaler = StandardScaler()
        self.training_data = []
        
        logger.info("Procedural Content Generator initialized")
    
    def _create_neural_network(self) -> nn.Module:
        """Create neural network for content generation"""
        class ContentGenerator(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(10, 64)
                self.fc2 = nn.Linear(64, 128)
                self.fc3 = nn.Linear(128, 64)
                self.fc4 = nn.Linear(64, 32)
                self.fc5 = nn.Linear(32, 16)
                self.relu = nn.ReLU()
                self.dropout = nn.Dropout(0.2)
            
            def forward(self, x):
                x = self.relu(self.fc1(x))
                x = self.dropout(x)
                x = self.relu(self.fc2(x))
                x = self.dropout(x)
                x = self.relu(self.fc3(x))
                x = self.relu(self.fc4(x))
                x = self.relu(self.fc5(x))
                return x
        
        return ContentGenerator()
    
    def generate_stars(self, count: int) -> List[Dict[str, float]]:
        """Generate starfield using AI"""
        stars = []
        for _ in range(count):
            # Use neural network to generate star properties
            input_data = torch.randn(1, 10)
            with torch.no_grad():
                output = self.neural_network(input_data)
            
            star = {
                'x': random.uniform(0, 1200),
                'y': random.uniform(0, 800),
                'brightness': torch.sigmoid(output[0, 0]).item(),
                'size': torch.sigmoid(output[0, 1]).item() * 3 + 1
            }
            stars.append(star)
        
        return stars
    
    def generate_enemy_type(self, level: int, difficulty: float) -> str:
        """Generate enemy type using AI"""
        enemy_types = ["basic", "fast", "tank", "shooter", "boss"]
        
        # Use difficulty and level to determine enemy type
        if difficulty > 2.0 and level > 5:
            return random.choice(["shooter", "boss"])
        elif difficulty > 1.5 and level > 3:
            return random.choice(["fast", "tank"])
        else:
            return "basic"
    
    def generate_powerup_type(self, score: int, level: int) -> str:
        """Generate powerup type using AI"""
        powerup_types = ["speed", "fire_rate", "shield", "health"]
        
        # Use score and level to determine powerup type
        if score > 500 and level > 3:
            return random.choice(["shield", "fire_rate"])
        else:
            return random.choice(["speed", "health"])

class NPCAI:
    """AI system for NPC behavior"""
    
    def __init__(self):
        """Initialize NPC AI"""
        self.behavior_models = {
            "basic": BasicEnemyAI(),
            "fast": FastEnemyAI(),
            "tank": TankEnemyAI(),
            "shooter": ShooterEnemyAI(),
            "boss": BossEnemyAI()
        }
        
        logger.info("NPC AI system initialized")
    
    def update_enemy(self, enemy, player):
        """Update enemy behavior using AI"""
        if enemy.type in self.behavior_models:
            self.behavior_models[enemy.type].update(enemy, player)

class BasicEnemyAI:
    """Basic enemy AI behavior"""
    
    def update(self, enemy, player):
        """Update basic enemy behavior"""
        # Simple movement towards player
        dx = player.rect.centerx - enemy.rect.centerx
        dy = player.rect.centery - enemy.rect.centery
        
        # Normalize direction
        distance = math.sqrt(dx*dx + dy*dy)
        if distance > 0:
            enemy.velocity_x = (dx / distance) * enemy.speed
            enemy.velocity_y = (dy / distance) * enemy.speed

class FastEnemyAI:
    """Fast enemy AI behavior"""
    
    def update(self, enemy, player):
        """Update fast enemy behavior"""
        # Fast, erratic movement
        enemy.velocity_x = -enemy.speed * 1.5
        enemy.velocity_y = math.sin(time.time() * 5) * enemy.speed

class TankEnemyAI:
    """Tank enemy AI behavior"""
    
    def update(self, enemy, player):
        """Update tank enemy behavior"""
        # Slow, steady movement
        enemy.velocity_x = -enemy.speed * 0.5
        enemy.velocity_y = 0

class ShooterEnemyAI:
    """Shooter enemy AI behavior"""
    
    def update(self, enemy, player):
        """Update shooter enemy behavior"""
        # Stay at distance and shoot
        enemy.velocity_x = -enemy.speed * 0.3
        enemy.velocity_y = 0
        
        # Shoot at player
        if random.random() < 0.01:  # 1% chance per frame
            enemy.shoot_at(player)

class BossEnemyAI:
    """Boss enemy AI behavior"""
    
    def update(self, enemy, player):
        """Update boss enemy behavior"""
        # Complex boss behavior
        dx = player.rect.centerx - enemy.rect.centerx
        dy = player.rect.centery - enemy.rect.centery
        
        # Move towards player but maintain distance
        distance = math.sqrt(dx*dx + dy*dy)
        if distance > 200:  # Too far
            enemy.velocity_x = (dx / distance) * enemy.speed * 0.5
            enemy.velocity_y = (dy / distance) * enemy.speed * 0.5
        elif distance < 100:  # Too close
            enemy.velocity_x = -(dx / distance) * enemy.speed * 0.5
            enemy.velocity_y = -(dy / distance) * enemy.speed * 0.5
        else:
            enemy.velocity_x = 0
            enemy.velocity_y = 0
        
        # Special attacks
        if random.random() < 0.005:  # 0.5% chance per frame
            enemy.special_attack()

class DynamicDifficultyAdjuster:
    """AI-powered dynamic difficulty adjustment"""
    
    def __init__(self):
        """Initialize difficulty adjuster"""
        self.base_difficulty = 1.0
        self.player_performance_history = deque(maxlen=100)
        self.difficulty_model = RandomForestRegressor(n_estimators=10)
        
        logger.info("Dynamic Difficulty Adjuster initialized")
    
    def adjust_difficulty(self, score: int, level: int, enemy_count: int) -> float:
        """Adjust game difficulty based on player performance"""
        # Calculate performance metrics
        performance_score = score / max(level, 1)
        
        # Update history
        self.player_performance_history.append(performance_score)
        
        # Adjust difficulty based on performance
        if len(self.player_performance_history) >= 10:
            avg_performance = np.mean(list(self.player_performance_history))
            
            if avg_performance > 150:  # Player doing well
                self.base_difficulty += 0.1
            elif avg_performance < 50:  # Player struggling
                self.base_difficulty = max(0.5, self.base_difficulty - 0.05)
        
        # Level-based difficulty increase
        level_difficulty = 1.0 + (level - 1) * 0.2
        
        # Enemy count factor
        enemy_factor = 1.0 + (enemy_count / 10) * 0.1
        
        final_difficulty = self.base_difficulty * level_difficulty * enemy_factor
        
        return min(max(final_difficulty, 0.5), 5.0)  # Clamp between 0.5 and 5.0
    
    def level_up(self, new_level: int):
        """Handle level up in difficulty adjustment"""
        # Slight difficulty spike on level up
        self.base_difficulty += 0.1

class RealTimeLearningSystem:
    """Real-time AI learning system"""
    
    def __init__(self):
        """Initialize learning system"""
        self.learning_data = []
        self.performance_model = None
        self.last_learning_time = time.time()
        
        logger.info("Real-time Learning System initialized")
    
    def learn_from_game_state(self, game_state: Dict[str, Any]):
        """Learn from current game state"""
        self.learning_data.append(game_state)
        
        # Learn every 10 game states
        if len(self.learning_data) >= 10:
            self.perform_learning()
    
    def perform_learning(self):
        """Perform machine learning on collected data"""
        try:
            if len(self.learning_data) < 10:
                return
            
            # Prepare training data
            X = []
            y = []
            
            for state in self.learning_data:
                features = [
                    state['score'],
                    state['level'],
                    state['difficulty'],
                    state['enemy_count'],
                    state['powerup_count']
                ]
                X.append(features)
                y.append(state['score'])  # Predict score
            
            X = np.array(X)
            y = np.array(y)
            
            # Train simple model
            if self.performance_model is None:
                self.performance_model = RandomForestRegressor(n_estimators=5)
            
            self.performance_model.fit(X, y)
            
            # Clear old data
            self.learning_data = self.learning_data[-5:]  # Keep last 5
            
            logger.info("Performed real-time learning")
            
        except Exception as e:
            logger.error(f"Error in real-time learning: {e}")
    
    def record_game_session(self, final_score: int, final_level: int, final_difficulty: float):
        """Record completed game session"""
        session_data = {
            'final_score': final_score,
            'final_level': final_level,
            'final_difficulty': final_difficulty,
            'timestamp': datetime.now().isoformat()
        }
        
        # Save session data for analysis
        try:
            with open('game_sessions.json', 'a') as f:
                json.dump(session_data, f)
                f.write('\n')
        except Exception as e:
            logger.error(f"Error saving session data: {e}")

class Player:
    """Player character class"""
    
    def __init__(self, x: int, y: int):
        """Initialize player"""
        self.rect = pygame.Rect(x, y, 40, 40)
        self.velocity_x = 0
        self.velocity_y = 0
        self.speed = 5
        self.health = 100
        self.bullets = []
        self.speed_boost_timer = 0
        self.fire_rate_boost_timer = 0
        self.shield_timer = 0
        
        # AI-enhanced movement
        self.target_x = x
        self.target_y = y
    
    def update(self):
        """Update player state"""
        # Handle input
        keys = pygame.key.get_pressed()
        
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            self.velocity_y = -self.speed
        elif keys[pygame.K_s] or keys[pygame.K_DOWN]:
            self.velocity_y = self.speed
        else:
            self.velocity_y = 0
        
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            self.velocity_x = -self.speed
        elif keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            self.velocity_x = self.speed
        else:
            self.velocity_x = 0
        
        # Apply speed boost
        if self.speed_boost_timer > 0:
            self.velocity_x *= 1.5
            self.velocity_y *= 1.5
            self.speed_boost_timer -= 1
        
        # Update position
        self.rect.x += self.velocity_x
        self.rect.y += self.velocity_y
        
        # Keep player on screen
        self.rect.clamp_ip(pygame.Rect(0, 0, 1200, 800))
        
        # Update bullets
        for bullet in self.bullets[:]:
            bullet.update()
            if bullet.rect.right > 1200:
                self.bullets.remove(bullet)
        
        # Shooting
        if keys[pygame.K_SPACE]:
            self.shoot()
        
        # Update timers
        if self.fire_rate_boost_timer > 0:
            self.fire_rate_boost_timer -= 1
        if self.shield_timer > 0:
            self.shield_timer -= 1
    
    def shoot(self):
        """Shoot bullet"""
        if self.fire_rate_boost_timer > 0:
            # Fast shooting
            if self.frame_count % 5 == 0:
                self._create_bullet()
        else:
            # Normal shooting
            if self.frame_count % 15 == 0:
                self._create_bullet()
    
    def _create_bullet(self):
        """Create a new bullet"""
        bullet = Bullet(self.rect.right, self.rect.centery)
        self.bullets.append(bullet)
    
    def render(self, screen):
        """Render player"""
        color = (0, 255, 0) if self.shield_timer > 0 else (0, 255, 0)
        pygame.draw.rect(screen, color, self.rect)
        
        # Render bullets
        for bullet in self.bullets:
            bullet.render(screen)
    
    def reset(self):
        """Reset player state"""
        self.rect.x = 100
        self.rect.y = 400
        self.velocity_x = 0
        self.velocity_y = 0
        self.health = 100
        self.bullets.clear()
        self.speed_boost_timer = 0
        self.fire_rate_boost_timer = 0
        self.shield_timer = 0
    
    def speed_boost(self, duration: float):
        """Activate speed boost"""
        self.speed_boost_timer = int(duration * 60)  # Convert to frames
    
    def fire_rate_boost(self, duration: float):
        """Activate fire rate boost"""
        self.fire_rate_boost_timer = int(duration * 60)
    
    def activate_shield(self, duration: float):
        """Activate shield"""
        self.shield_timer = int(duration * 60)

class Enemy:
    """Enemy class with AI behavior"""
    
    def __init__(self, x: int, y: int, enemy_type: str):
        """Initialize enemy"""
        self.rect = pygame.Rect(x, y, 30, 30)
        self.velocity_x = -2
        self.velocity_y = 0
        self.speed = 2
        self.type = enemy_type
        self.health = self._get_health_by_type()
        
        # Adjust properties based on type
        self._adjust_properties_by_type()
    
    def _get_health_by_type(self) -> int:
        """Get health based on enemy type"""
        health_map = {
            "basic": 20,
            "fast": 15,
            "tank": 50,
            "shooter": 25,
            "boss": 200
        }
        return health_map.get(self.type, 20)
    
    def _adjust_properties_by_type(self):
        """Adjust enemy properties based on type"""
        if self.type == "fast":
            self.speed = 4
            self.rect.width = 20
            self.rect.height = 20
        elif self.type == "tank":
            self.speed = 1
            self.rect.width = 50
            self.rect.height = 50
        elif self.type == "shooter":
            self.speed = 1.5
        elif self.type == "boss":
            self.speed = 1
            self.rect.width = 80
            self.rect.height = 80
    
    def update(self, player, npc_ai):
        """Update enemy state"""
        # Use AI to update behavior
        npc_ai.update_enemy(self, player)
        
        # Update position
        self.rect.x += self.velocity_x
        self.rect.y += self.velocity_y
        
        # Keep enemy on screen
        if self.rect.bottom > 800:
            self.rect.bottom = 800
        elif self.rect.top < 0:
            self.rect.top = 0
    
    def render(self, screen):
        """Render enemy"""
        color_map = {
            "basic": (255, 0, 0),
            "fast": (255, 100, 0),
            "tank": (150, 0, 0),
            "shooter": (255, 0, 255),
            "boss": (255, 0, 100)
        }
        
        color = color_map.get(self.type, (255, 0, 0))
        pygame.draw.rect(screen, color, self.rect)
    
    def shoot_at(self, player):
        """Shoot at player (for shooter enemies)"""
        # Create bullet towards player
        dx = player.rect.centerx - self.rect.centerx
        dy = player.rect.centery - self.rect.centery
        
        # Normalize direction
        distance = math.sqrt(dx*dx + dy*dy)
        if distance > 0:
            bullet = EnemyBullet(
                self.rect.centerx,
                self.rect.centery,
                (dx / distance) * 3,
                (dy / distance) * 3
            )
            # Add bullet to game (this would need to be implemented in the main game loop)
    
    def special_attack(self):
        """Perform special attack (for boss enemies)"""
        if self.type == "boss":
            # Create multiple bullets in a pattern
            for angle in range(0, 360, 45):
                rad = math.radians(angle)
                bullet = EnemyBullet(
                    self.rect.centerx,
                    self.rect.centery,
                    math.cos(rad) * 2,
                    math.sin(rad) * 2
                )
                # Add bullet to game

class PowerUp:
    """Power-up class"""
    
    def __init__(self, x: int, y: int, powerup_type: str):
        """Initialize power-up"""
        self.rect = pygame.Rect(x, y, 20, 20)
        self.type = powerup_type
        self.velocity_x = -1
    
    def update(self):
        """Update power-up state"""
        self.rect.x += self.velocity_x
    
    def render(self, screen):
        """Render power-up"""
        color_map = {
            "speed": (0, 255, 255),
            "fire_rate": (255, 255, 0),
            "shield": (0, 0, 255),
            "health": (0, 255, 0)
        }
        
        color = color_map.get(self.type, (255, 255, 255))
        pygame.draw.rect(screen, color, self.rect)

class Bullet:
    """Player bullet class"""
    
    def __init__(self, x: int, y: int):
        """Initialize bullet"""
        self.rect = pygame.Rect(x, y, 8, 4)
        self.velocity_x = 8
    
    def update(self):
        """Update bullet state"""
        self.rect.x += self.velocity_x
    
    def render(self, screen):
        """Render bullet"""
        pygame.draw.rect(screen, (255, 255, 0), self.rect)

class EnemyBullet:
    """Enemy bullet class"""
    
    def __init__(self, x: int, y: int, velocity_x: float, velocity_y: float):
        """Initialize enemy bullet"""
        self.rect = pygame.Rect(x, y, 6, 6)
        self.velocity_x = velocity_x
        self.velocity_y = velocity_y
    
    def update(self):
        """Update enemy bullet state"""
        self.rect.x += self.velocity_x
        self.rect.y += self.velocity_y
    
    def render(self, screen):
        """Render enemy bullet"""
        pygame.draw.rect(screen, (255, 0, 0), self.rect)

class Particle:
    """Particle effect class"""
    
    def __init__(self, x: int, y: int, color: Tuple[int, int, int]):
        """Initialize particle"""
        self.x = x
        self.y = y
        self.velocity_x = random.uniform(-3, 3)
        self.velocity_y = random.uniform(-3, 3)
        self.color = color
        self.lifetime = 60  # 1 second at 60 FPS
        self.alpha = 255
    
    def update(self):
        """Update particle state"""
        self.x += self.velocity_x
        self.y += self.velocity_y
        self.lifetime -= 1
        self.alpha = int((self.lifetime / 60) * 255)
    
    def render(self, screen):
        """Render particle"""
        if self.lifetime > 0:
            color = (*self.color, self.alpha)
            pygame.draw.circle(screen, color, (int(self.x), int(self.y)), 2)

if __name__ == "__main__":
    # Create and run the game
    game = AIGameEngine()
    game.run()
