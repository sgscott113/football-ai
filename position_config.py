"""
Position-specific configuration for multi-position fantasy prediction.
Defines thresholds, sequence lengths, and feature sets per position.
"""

class PositionConfig:
    """Base configuration for a position"""
    
    def __init__(self):
        self.position = None
        self.sequence_length = 8
        self.min_games = 8
        self.startable_threshold = 10.0  # Points threshold for "startable" (boom/bust)
        self.feature_names = []
        
    def __repr__(self):
        return f"{self.position}Config(seq_len={self.sequence_length}, threshold={self.startable_threshold})"


class RBConfig(PositionConfig):
    """Running Back configuration"""
    
    def __init__(self):
        super().__init__()
        self.position = 'RB'
        self.sequence_length = 8
        self.min_games = 8
        self.startable_threshold = 10.0  # RB scoring: typically lower
        
        self.feature_names = [
            "carries", "rush_yds", "rush_tds",
            "targets", "rec_yds", "rec_tds",
            "points", "snap_count", "injured"
        ]


class WRConfig(PositionConfig):
    """Wide Receiver configuration"""
    
    def __init__(self):
        super().__init__()
        self.position = 'WR'
        self.sequence_length = 8
        self.min_games = 8
        self.startable_threshold = 10.0  # Similar to RB
        
        self.feature_names = [
            "targets", "rec_yds", "rec_tds",
            "carries", "rush_yds", "rush_tds",
            "points", "snap_count", "injured"
        ]


class TEConfig(PositionConfig):
    """Tight End configuration"""
    
    def __init__(self):
        super().__init__()
        self.position = 'TE'
        self.sequence_length = 8
        self.min_games = 8
        self.startable_threshold = 8.0  # TEs score less on average
        
        self.feature_names = [
            "targets", "rec_yds", "rec_tds",
            "points", "snap_count", "injured"
        ]


class QBConfig(PositionConfig):
    """Quarterback configuration"""
    
    def __init__(self):
        super().__init__()
        self.position = 'QB'
        self.sequence_length = 8
        self.min_games = 8
        self.startable_threshold = 15.0  # QBs score higher on average
        
        self.feature_names = [
            "pass_attempts", "pass_completions", "pass_yds", "pass_tds",
            "interceptions", "rush_yds", "rush_tds",
            "points", "snap_count", "injured"
        ]


class DEFConfig(PositionConfig):
    """Defense/ST configuration"""
    
    def __init__(self):
        super().__init__()
        self.position = 'DEF'
        self.sequence_length = 4  # Shorter sequence for defenses (more volatile)
        self.min_games = 6
        self.startable_threshold = 6.0  # DEF/ST scoring is different
        
        self.feature_names = [
            "sacks", "interceptions", "defensive_tds", "fumbles_recovered",
            "points", "snap_count"  # No injury for defenses
        ]


def get_position_config(position: str) -> PositionConfig:
    """
    Factory function to get position-specific configuration
    
    Args:
        position: One of 'QB', 'RB', 'WR', 'TE', 'DEF'
    
    Returns:
        PositionConfig instance for that position
    
    Raises:
        ValueError if position not supported
    """
    position = position.upper()
    
    config_map = {
        'QB': QBConfig,
        'RB': RBConfig,
        'WR': WRConfig,
        'TE': TEConfig,
        'DEF': DEFConfig,
    }
    
    if position not in config_map:
        raise ValueError(
            f"Unsupported position: {position}. "
            f"Must be one of: {', '.join(config_map.keys())}"
        )
    
    return config_map[position]()


# Default to RB for backward compatibility
DEFAULT_POSITION = 'RB'
DEFAULT_CONFIG = get_position_config(DEFAULT_POSITION)
