#!/usr/bin/env python3
"""
Launch script for the Master Control Panel
"""

import subprocess
import sys
import os

def main():
    print("🚀 Launching Master Control Panel...")
    print("=" * 50)
    
    # Check if we're in the right directory
    if not os.path.exists("src/master_control_panel.py"):
        print("❌ Error: master_control_panel.py not found!")
        print("Please run this script from the project root directory.")
        return
    
    # Launch the master control panel
    try:
        print("📱 Starting Streamlit Master Control Panel...")
        print("🌐 The interface will open in your browser at: http://localhost:8501")
        print("⏳ Please wait for the interface to load...")
        print("\n💡 Use Ctrl+C to stop the server when done.")
        
        # Launch Streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            "src/master_control_panel.py", 
            "--server.port", "8501",
            "--server.headless", "false"
        ])
        
    except KeyboardInterrupt:
        print("\n🛑 Master Control Panel stopped by user.")
    except Exception as e:
        print(f"❌ Error launching Master Control Panel: {e}")

if __name__ == "__main__":
    main()
