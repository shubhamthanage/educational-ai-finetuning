#!/usr/bin/env python3
"""
macOS-Compatible Demo Launcher
Automatically detects platform and runs appropriate demo
"""

import os
import sys
import subprocess
import platform
import logging
import socket

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def check_port(port):
    """Check if a port is available"""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(('localhost', port))
            return True
    except OSError:
        return False

def find_available_port(start_port=8501):
    """Find an available port starting from start_port"""
    port = start_port
    while port < start_port + 10:  # Try up to 10 ports
        if check_port(port):
            return port
        port += 1
    return start_port  # Fallback to original port

def check_requirements():
    """Check if all requirements are installed"""
    try:
        import streamlit
        import torch
        import transformers
        logger.info("✅ All required packages are available")
        return True
    except ImportError as e:
        logger.error(f"❌ Missing required package: {e}")
        logger.error("Please run: pip install -r requirements.txt")
        return False

def run_macos_demo():
    """Run the macOS-compatible demo"""
    logger.info("🍎 Running macOS-compatible demo...")
    
    # Find available port
    port = find_available_port()
    if port != 8501:
        logger.info(f"Port 8501 is busy, using port {port}")
    
    try:
        cmd = [
            "streamlit", "run", "src/demo_app_macos.py",
            "--server.port", str(port),
            "--server.address", "0.0.0.0"
        ]
        
        subprocess.run(cmd)
        
    except KeyboardInterrupt:
        logger.info("Demo application stopped by user")
    except Exception as e:
        logger.error(f"❌ Demo application failed: {e}")

def run_simple_demo():
    """Run the simple demo as fallback"""
    logger.info("🔄 Running simple demo as fallback...")
    
    # Find available port
    port = find_available_port()
    if port != 8501:
        logger.info(f"Port 8501 is busy, using port {port}")
    
    try:
        cmd = [
            "streamlit", "run", "src/demo_app_simple.py",
            "--server.port", str(port),
            "--server.address", "0.0.0.0"
        ]
        
        subprocess.run(cmd)
        
    except KeyboardInterrupt:
        logger.info("Demo application stopped by user")
    except Exception as e:
        logger.error(f"❌ Demo application failed: {e}")

def main():
    """Main function"""
    logger.info("🎓 Educational AI Fine-tuning Demo Starting...")
    logger.info(f"Platform: {platform.system()} {platform.machine()}")
    
    # Check requirements
    if not check_requirements():
        sys.exit(1)
    
    # Detect platform and run appropriate demo
    system = platform.system().lower()
    
    if system == "darwin":  # macOS
        logger.info("Detected macOS - using compatible demo")
        try:
            run_macos_demo()
        except Exception as e:
            logger.error(f"macOS demo failed: {e}")
            logger.info("Falling back to simple demo...")
            run_simple_demo()
    else:
        logger.info("Detected non-macOS system - using simple demo")
        run_simple_demo()
    
    logger.info("🎉 Demo completed!")

if __name__ == "__main__":
    main()
