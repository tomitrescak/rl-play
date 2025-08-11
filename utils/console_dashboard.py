"""
Console Dashboard for DDQN Training

This module provides a textual-based TUI dashboard that works with threading:
- Left panel: General startup messages and system info (scrollable)
- Right top: Training summary and statistics
- Right bottom: Episode-specific messages and progress (scrollable)

Uses textual with proper threading support.
"""

import time
import os
import sys
import atexit
from datetime import datetime
from typing import Dict, Any, List, Optional
import threading
import queue


from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import RichLog, DataTable, Static, Header
from textual.reactive import reactive
from textual.screen import Screen

from visualization.live_visualizer import LiveTrainingVisualizer



class TrainingDashboard(Screen):
    """Main dashboard screen with proper layout."""
    
    CSS = """
    Screen {
        layout: horizontal;
    }
    
    #startup_panel {
        width: 50%;
        height: 100%;
        dock: left;
        /* border removed so the RichLog can own the border + title */
        padding: 1;
    }
    
    #right_panel {
        width: 50%;
        height: 100%;
        dock: right;
        layout: vertical;
    }
    
    #training_stats {
        height: 50%;
        border: solid lightblue;
        padding: 1;
    }
    
    #episode_panel {
        height: 50%;
        /* border removed so the RichLog can own the border + title */
        padding: 1;
    }
    
    /* Add borders directly on the logs; titles are set via Python border_title */
    #startup_log {
        border: solid lightgreen;
    }
    
    #episode_log {
        border: solid yellow;
    }
    
    RichLog {
        scrollbar-gutter: stable;
        overflow: auto;
    }
    
    DataTable {
        scrollbar-gutter: stable;
        overflow: auto;
    }
    """
    
    def __init__(self):
        super().__init__()
        self.startup_log = None
        self.episode_log = None
        self.training_table = None
        
    def compose(self):
        """Create the dashboard layout."""
        # Left panel - startup messages
        with Vertical(id="startup_panel"):
            self.startup_log = RichLog(
                markup=True,
                auto_scroll=True,
                wrap=True,
                highlight=True,
                max_lines=1000,
                id="startup_log",
            )
            # Keep programmatic border title too (works when a border is present)
            self.startup_log.border_title = "🎯 System Startup & Configuration"
            yield self.startup_log
        
        # Right panel container
        with Vertical(id="right_panel"):
            # Top right - training stats
            self.training_table = DataTable(
                show_header=True,
                show_row_labels=False,
                zebra_stripes=True,
                id="training_stats"
            )
            self.training_table.border_title = "📊 Training Summary"
            self.training_table.add_columns("Metric", "Value", "Trend")
            yield self.training_table
            
            # Bottom right - episode messages
            with Vertical(id="episode_panel"):
                self.episode_log = RichLog(
                    markup=True,
                    auto_scroll=True,
                    wrap=True,
                    highlight=True,
                    max_lines=1000,
                    id="episode_log",
                )
                # Keep programmatic border title too (works when a border is present)
                self.episode_log.border_title = "🎮 Episode Progress"
                yield self.episode_log


class TrainingDashboardApp(App):
    """Textual TUI application for training dashboard."""
    
    TITLE = "DDQN Training Dashboard"
    SUB_TITLE = "Real-time Training Monitoring"
    
    def __init__(self):
        super().__init__()
        self.dashboard_screen = None
        # Provide a back-reference so the App can pull messages from the queue
        self.dashboard_instance = None
        
    def on_mount(self) -> None:
        """Called when app starts."""
        self.dashboard_screen = TrainingDashboard()
        self.push_screen(self.dashboard_screen)
        
        # Schedule periodic processing of messages once the event loop is running
        self.set_timer(0.1, self._process_dashboard_messages)
        
    def _process_dashboard_messages(self):
        """Timer callback to process dashboard messages from the queue."""
        if self.dashboard_instance:
            self.dashboard_instance.process_messages()
        # Reschedule next tick
        self.set_timer(0.1, self._process_dashboard_messages)

    def add_startup_message(self, message: str):
        """Add a message to the startup log."""
        if self.dashboard_screen and self.dashboard_screen.startup_log:
            timestamp = datetime.now().strftime("%H:%M:%S")
            # Add color coding based on message content
            if "🚀" in message or "GPU" in message:
                self.dashboard_screen.startup_log.write(f"[bold green]{timestamp}[/bold green] {message}")
            elif "⚠️" in message or "Error" in message:
                self.dashboard_screen.startup_log.write(f"[bold red]{timestamp}[/bold red] {message}")
            elif "💻" in message or "CPU" in message:
                self.dashboard_screen.startup_log.write(f"[bold blue]{timestamp}[/bold blue] {message}")
            else:
                self.dashboard_screen.startup_log.write(f"[dim]{timestamp}[/dim] {message}")
    
    def add_episode_message(self, message: str):
        """Add a message to the episode log."""
        if self.dashboard_screen and self.dashboard_screen.episode_log:
            timestamp = datetime.now().strftime("%H:%M:%S")
            # Add color coding based on message content
            if "Episode" in message and ("started" in message or "complete" in message):
                self.dashboard_screen.episode_log.write(f"[bold yellow]{timestamp}[/bold yellow] {message}")
            elif "✅" in message or "SUCCESS" in message or "Goal" in message:
                self.dashboard_screen.episode_log.write(f"[bold green]{timestamp}[/bold green] {message}")
            elif "❌" in message or "FAILED" in message:
                self.dashboard_screen.episode_log.write(f"[bold red]{timestamp}[/bold red] {message}")
            elif "⚠️" in message or "WARNING" in message:
                self.dashboard_screen.episode_log.write(f"[bold yellow]{timestamp}[/bold yellow] {message}")
            elif "Step" in message and "Action" in message:
                self.dashboard_screen.episode_log.write(f"[cyan]{timestamp}[/cyan] {message}")
            else:
                self.dashboard_screen.episode_log.write(f"[dim]{timestamp}[/dim] {message}")
    
    def update_training_stats(self, stats: Dict[str, Any]):
        """Update training statistics table."""
        if self.dashboard_screen and self.dashboard_screen.training_table:
            # Clear existing rows
            self.dashboard_screen.training_table.clear()
            
            # Add updated stats with color coding and trends
            for key, value in stats.items():
                if isinstance(value, float):
                    # Format value
                    formatted_value = f"{value:.4f}"
                    
                    # Add trend indicator and color coding
                    if key == "Loss":
                        if value < 0.05:
                            trend = "📉 Excellent"
                            color = "green"
                        elif value < 0.1:
                            trend = "📉 Good"
                            color = "yellow"
                        else:
                            trend = "📈 High"
                            color = "red"
                        self.dashboard_screen.training_table.add_row(
                            key, 
                            f"[{color}]{formatted_value}[/{color}]", 
                            f"[{color}]{trend}[/{color}]"
                        )
                    elif key == "Reward":
                        if value > 50:
                            trend = "📈 Excellent"
                            color = "green"
                        elif value > 20:
                            trend = "📈 Good"
                            color = "yellow"
                        else:
                            trend = "📉 Low"
                            color = "red"
                        self.dashboard_screen.training_table.add_row(
                            key, 
                            f"[{color}]{formatted_value}[/{color}]", 
                            f"[{color}]{trend}[/{color}]"
                        )
                    elif key == "Success Rate":
                        if value > 0.8:
                            trend = "📈 Excellent"
                            color = "green"
                        elif value > 0.5:
                            trend = "📈 Good"
                            color = "yellow"
                        else:
                            trend = "📉 Poor"
                            color = "red"
                        self.dashboard_screen.training_table.add_row(
                            key, 
                            f"[{color}]{formatted_value}[/{color}]", 
                            f"[{color}]{trend}[/{color}]"
                        )
                    elif key == "Epsilon":
                        if value < 0.2:
                            trend = "🎯 Exploiting"
                            color = "green"
                        elif value < 0.5:
                            trend = "⚖️ Balanced"
                            color = "yellow"
                        else:
                            trend = "🔍 Exploring"
                            color = "blue"
                        self.dashboard_screen.training_table.add_row(
                            key, 
                            f"[{color}]{formatted_value}[/{color}]", 
                            f"[{color}]{trend}[/{color}]"
                        )
                    else:
                        self.dashboard_screen.training_table.add_row(key, formatted_value, "")
                else:
                    self.dashboard_screen.training_table.add_row(key, str(value), "")


class ConsoleDashboard:
    """Thread-safe console dashboard wrapper that runs in main thread."""
    
    def __init__(self):
        self.app = None
        self.active = False
        self.message_queue = queue.Queue()
        self.lock = threading.Lock()
        # Ensure terminal is restored on interpreter shutdown
        atexit.register(self._restore_terminal)
        
    def start(self):
        """Start the dashboard. This must be called from the main thread."""
        self.active = True
        self._should_run = True
        
        try:
            self.app = TrainingDashboardApp()
            # Hand over a reference so the app can process messages via its timer
            self.app.dashboard_instance = self
            # Run the app - this will block until exit
            self.app.run()
        except Exception as e:
            print(f"Dashboard error: {e}")
            print("Falling back to console mode")
            self.active = False
            # Process messages from queue and print them
            self._process_fallback_messages()
    
    def process_messages(self):
        """Process messages from the queue. Called by the App timer on the main loop."""
        if not self.active or not self.app:
            return
            
        try:
            while not self.message_queue.empty():
                msg_type, data = self.message_queue.get_nowait()
                
                if msg_type == "startup":
                    self.app.add_startup_message(data)
                elif msg_type == "episode":
                    self.app.add_episode_message(data)
                elif msg_type == "stats":
                    self.app.update_training_stats(data)
                elif msg_type == "control" and data == "exit":
                    # Exit the app from within the main loop context
                    self.app.exit()
                    self.active = False
                    self._should_run = False
                    break
                    
        except queue.Empty:
            pass
        except Exception as e:
            print(f"Error processing messages: {e}")
    
    def _process_fallback_messages(self):
        """Process messages when running in fallback mode."""
        while self._should_run:
            try:
                msg_type, data = self.message_queue.get(timeout=0.1)
                
                if msg_type == "startup":
                    print(f"[STARTUP] {data}")
                elif msg_type == "episode":
                    print(f"[EPISODE] {data}")
                elif msg_type == "stats":
                    print("\n[TRAINING STATS]")
                    for key, value in data.items():
                        print(f"  {key}: {value}")
                    
            except queue.Empty:
                continue
            except Exception:
                break
        
    def stop(self):
        """Stop the dashboard."""
        # Request a graceful exit handled on the app loop
        if self.app:
            try:
                self.message_queue.put_nowait(("control", "exit"))
            except Exception:
                try:
                    self.app.exit()
                except Exception:
                    pass
        else:
            # Fallback mode: stop the printing loop
            self._should_run = False
        
        # Best-effort restore of terminal no matter what
        self._restore_terminal()
    
    def add_startup_message(self, message: str, style: str = "default"):
        """Add a message to the startup section."""
        try:
            self.message_queue.put_nowait(("startup", message))
        except queue.Full:
            print(f"[STARTUP] {message}")  # Fallback if queue is full
    
    def update_training_stats(self, stats: Dict[str, Any]):
        """Update training statistics."""
        try:
            self.message_queue.put_nowait(("stats", stats))
        except queue.Full:
            print("\n[TRAINING STATS]")
            for key, value in stats.items():
                print(f"  {key}: {value}")
    
    def add_episode_message(self, message: str):
        """Add a message to the episode section."""
        try:
            self.message_queue.put_nowait(("episode", message))
        except queue.Full:
            print(f"[EPISODE] {message}")  # Fallback if queue is full
    
    def clear_section(self, section: str):
        """Clear messages from a specific section."""
        # For textual, logs auto-scroll and tables are replaced entirely
        pass

    def _restore_terminal(self):
        """Best-effort restore of terminal modes after TUI exit.
        Prevents artifacts like "13M35: command not found" from mouse/alt screen leftovers.
        """
        try:
            # Disable mouse tracking and exit alt screen; show cursor
            sys.stdout.write(
                "\x1b[?1000l"  # X10 mouse off
                "\x1b[?1002l"  # Button event mouse off
                "\x1b[?1003l"  # Any event mouse off
                "\x1b[?1005l"  # UTF-8 mouse off
                "\x1b[?1006l"  # SGR mouse off
                "\x1b[?1015l"  # urxvt mouse off
                "\x1b[?2004l"  # bracketed paste off
                "\x1b[?25h"    # show cursor
                "\x1b[?1049l"  # leave alt screen buffer
                "\x1b[?47l"    # leave alternate screen (legacy)
            )
            sys.stdout.flush()
        except Exception:
            pass
        try:
            if sys.stdin and sys.stdin.isatty():
                os.system('stty sane')
        except Exception:
            pass


# Global dashboard instance
dashboard = None

def init_dashboard():
    """Initialize the global dashboard."""
    global dashboard
    dashboard = ConsoleDashboard()
    return dashboard

def get_dashboard() -> Optional[ConsoleDashboard]:
    """Get the global dashboard instance."""
    return dashboard

def startup_message(message: str, style: str = "default"):
    """Add a startup message to the dashboard."""
    if dashboard:
        dashboard.add_startup_message(message, style)
    else:
        print(message)  # Fallback to regular print

def training_stats(stats: Dict[str, Any]):
    """Update training statistics in the dashboard."""
    if dashboard:
        dashboard.update_training_stats(stats)

def episode_message(message: str):
    """Add an episode message to the dashboard."""
    if dashboard:
        dashboard.add_episode_message(message)
    else:
        print(message)  # Fallback to regular print

def start_dashboard():
    """Start the dashboard if it exists."""
    if dashboard:
        dashboard.start()

def stop_dashboard():
    """Stop the dashboard if it exists."""
    if dashboard:
        dashboard.stop()

def run_dashboard_with_worker(worker, *args, close_on_worker_finish: bool = False, **kwargs):
    """Run the dashboard on the main thread and a worker (training) in a background thread.
    By default, the dashboard stays open after the worker finishes and will only
    close when the user quits. Set close_on_worker_finish=True to auto-close.
    """
    init_dashboard()

    # Try to pass the cancel/stop event if the worker supports it (optional)
    import inspect
    try:
        params = inspect.signature(worker).parameters
    except Exception:
        params = {}

    def _wrapped_worker():
        try:
            if 'cancel_event' in params:
                worker(*args, cancel_event=None, **kwargs)
            elif 'stop_event' in params:
                worker(*args, stop_event=None, **kwargs)
            else:
                worker(*args, **kwargs)
        finally:

            if close_on_worker_finish:
                try:
                    get_dashboard().message_queue.put_nowait(("control", "exit"))
                except Exception:
                    pass

    thread = threading.Thread(target=_wrapped_worker, daemon=True)
    thread.start()

    start_dashboard()  # blocks on main thread
    # Optionally, if you want to wait for worker before returning, uncomment:
    # thread.join(timeout=None)

