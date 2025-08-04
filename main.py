#!/usr/bin/env python3
"""
Vietnamese Audio Learning Tool
Main entry point for the application
"""

import os
import sys
from pathlib import Path

# Add the current directory to Python path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

def main():
    """Main function to launch the Vietnamese Audio Learning Tool"""
    try:
        from interface.gradio_app import create_interface
        
        print("🎓 Starting Vietnamese Audio Learning Tool...")
        print("📝 Loading components...")
        
        # Create and launch the interface
        print("📦 Creating interface...")
        app = create_interface()
        print("✅ Interface created successfully!")
        
        print("✅ Application ready!")
        print("🌐 Open your browser and go to the provided URL")
        print("📖 Upload a Vietnamese audio file to get started")
        
        app.launch(
            share=True,
            server_name="0.0.0.0",
            server_port=7866,
            show_error=True
        )
        
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
        sys.exit(0)
    except Exception as e:
        print(f"❌ Error starting application: {e}")
        print("\n🔧 Troubleshooting:")
        print("1. Make sure all dependencies are installed: pip install -r requirements.txt")
        print("2. Check if you have GOOGLE_API_KEY in your .env file")
        print("3. Ensure you have sufficient disk space for model downloads")
        sys.exit(1)

if __name__ == "__main__":
    main()