"""
Audio Manager — sound and music playback stub.

Provides a simple interface for playing one-shot sounds and looping music tracks.
The pygame.mixer backend is used when available; otherwise all calls are no-ops.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SoundTrack:
    """A registered audio asset."""
    name: str
    path: str
    volume: float = 1.0  # [0..1]
    loop: bool = False


class AudioManager:
    """Manages loaded sounds, music, and playback volume controls."""

    def __init__(self) -> None:
        self._tracks: Dict[str, SoundTrack] = {}
        self._sfx_cache: Dict[str, Any] = {}  # name -> sound object
        self._music_volume = 0.8
        self._sfx_volume = 1.0
        self._muted = False

    def init(self) -> bool:
        """Initialize audio backend."""
        try:
            import pygame.mixer
            pygame.mixer.init()
            logger.info("Audio manager initialized")
            return True
        except (ImportError, RuntimeError):
            logger.warning("Audio unavailable — all playback is no-op")
            return False

    def shutdown(self) -> None:
        """Release audio resources."""
        try:
            import pygame.mixer
            pygame.mixer.quit()
        except Exception:
            pass
        self._tracks.clear()
        self._sfx_cache.clear()

    # ------------------------------------------------------------------
    # Asset management
    # ------------------------------------------------------------------

    def register_sound(self, name: str, path: str, loop: bool = False) -> SoundTrack:
        """Register a sound track (music or SFX)."""
        track = SoundTrack(name=name, path=path, loop=loop)
        self._tracks[name] = track
        logger.debug("Registered audio asset '%s'", name)
        return track

    def unregister_sound(self, name: str) -> bool:
        return self._tracks.pop(name, None) is not None

    @property
    def music_volume(self) -> float:
        return self._music_volume

    @music_volume.setter
    def music_volume(self, value: float) -> None:
        self._music_volume = max(0.0, min(1.0, value))
        if hasattr(self, "_pygame_mixer_music"):
            import pygame.mixer
            pygame.mixer.music.set_volume(value * self._music_volume)

    @property
    def sfx_volume(self) -> float:
        return self._sfx_volume

    @sfx_volume.setter
    def sfx_volume(self, value: float) -> None:
        self._sfx_volume = max(0.0, min(1.0, value))

    # ------------------------------------------------------------------
    # Playback
    # ------------------------------------------------------------------

    def play_music(self, name: str) -> bool:
        """Start playing a looping music track."""
        track = self._tracks.get(name)
        if track is None:
            logger.warning("Music track '%s' not found", name)
            return False
        try:
            import pygame.mixer
            pygame.mixer.music.load(track.path)
            pygame.mixer.music.set_volume(self._music_volume * track.volume)
            pygame.mixer.music.play(-1 if track.loop else 0)
            logger.info("Playing music '%s'", name)
            return True
        except (ImportError, RuntimeError):
            return False

    def stop_music(self) -> None:
        try:
            import pygame.mixer
            pygame.mixer.music.stop()
        except Exception:
            pass

    def play_sfx(self, name: str) -> bool:
        """Play a one-shot sound effect."""
        track = self._tracks.get(name)
        if track is None:
            return False
        try:
            import pygame.mixer
            if name not in self._sfx_cache:
                self._sfx_cache[name] = pygame.mixer.Sound(track.path)
            sfx = self._sfx_cache[name]
            sfx.set_volume(self._sfx_volume * track.volume)
            sfx.play()
            return True
        except (ImportError, RuntimeError):
            return False

    @property
    def muted(self) -> bool:
        return self._muted

    @muted.setter
    def muted(self, value: bool) -> None:
        self._muted = value
        vol = 0.0 if value else 1.0
        try:
            import pygame.mixer
            pygame.mixer.music.set_volume(vol * self._music_volume)
        except Exception:
            pass
