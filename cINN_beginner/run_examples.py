"""
Run the minimal FrEIA example
"""

import sys
import os
import subprocess


def run_example(example_name, description):
    """Run a single example"""
    print(f"\n{'='*60}")
    print(f"Running example: {example_name}")
    print(f"Description: {description}")
    print(f"{'='*60}")
    
    try:
        # dependency check
        try:
            import FrEIA  # noqa: F401
        except Exception:
            print("Error: FrEIA is not installed. Please run: pip install -r requirements.txt")
            return
        # Run the script directly
        cmd = [sys.executable, example_name]
        # Force UTF-8 output from the subprocess for reliable rendering
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        # Allow timeout override via env var, default 300s
        timeout_s = int(env.get("RUN_EXAMPLE_TIMEOUT", "300"))
        # Stream child process output directly to this terminal
        result = subprocess.run(cmd, timeout=timeout_s, env=env)
        
        if result.returncode == 0:
            print(f"✅ {example_name} finished successfully!")
        else:
            print(f"❌ {example_name} failed (exit={result.returncode})")
                
    except subprocess.TimeoutExpired:
        print(f"⏰ {example_name} timed out!")
    except Exception as e:
        print(f"❌ Error while running {example_name}: {e}")
    finally:
        pass


def main():
    """Main entrypoint"""
    print("FrEIA INN Minimal Example Runner")
    print("=" * 60)
    
    # Ensure example exists
    if not os.path.exists('freia_minimal_example.py'):
        print("Error: freia_minimal_example.py not found in project root")
        return
    
    # Example list
    examples = [("freia_minimal_example.py", "Minimal FrEIA INN example")]
    
    # Run all examples (from project root)
    for example_name, description in examples:
        if os.path.exists(example_name):
            run_example(example_name, description)
        else:
            print(f"⚠️  Example file not found: {example_name}")
    
    print(f"\n{'='*60}")
    print("All examples finished!")
    print("=" * 60)


if __name__ == "__main__":
    main()

