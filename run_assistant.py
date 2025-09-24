import nltk
import asyncio
from src.core.assistant import SalesforceRAGAssistant
import signal
import uuid

# Download required NLTK data
try:
    nltk.download("punkt_tab")
except Exception as e:
    print(f"Warning: Failed to download NLTK data: {e}")


def create_default_analysis():
    """Create default analysis state structure"""
    return {
        "is_lwc": False,
        "is_apex": False,
        "is_test_class": False,
        "is_jest_test": False,
        "operation_type": None,
        "collection_name": None,
    }


def handle_interrupt(signum, frame):
    """Handle interrupt signal"""
    raise KeyboardInterrupt


async def force_cleanup(assistant):
    """Force cleanup without triggering workflow"""
    if assistant is not None:
        try:
            # Reset internal state
            assistant._current_analysis = create_default_analysis()
            assistant.thread_id = str(uuid.uuid4())

            # Clear caches
            if hasattr(assistant, "context_manager"):
                assistant.context_manager.token_cache.clear()
                assistant.context_manager.context_cache.clear()

            print("\n✨ Forced cleanup completed")
        except Exception as e:
            print(f"\n⚠️ Error during forced cleanup: {str(e)}")


async def run_assistant():
    """Main function to run the assistant"""
    # Set up signal handlers
    signal.signal(signal.SIGINT, handle_interrupt)

    while True:
        assistant = None
        try:
            assistant = SalesforceRAGAssistant()
            await assistant.initialize()

            while True:
                try:
                    query = input("\nEnter your query (Ctrl+C to restart): ").strip()
                    if not query:
                        continue

                    response = await assistant.run(query)
                    print("\n🤖 Assistant Response:")
                    print("-" * 50)
                    print(response)
                    print("-" * 50)

                except KeyboardInterrupt:
                    print("\nInterrupted by user. Forcing cleanup...")
                    await force_cleanup(assistant)
                    break

                except EOFError:
                    print("\nInput stream closed.")
                    await force_cleanup(assistant)
                    break

        except KeyboardInterrupt:
            print("\nInterrupted during initialization. Restarting...")
            if assistant:
                await force_cleanup(assistant)
            continue

        except Exception as e:
            print(f"\n❌ Error occurred: {str(e)}")
            if assistant:
                await force_cleanup(assistant)
            print("Restarting in 2 seconds...")
            await asyncio.sleep(2)
            continue


if __name__ == "__main__":
    while True:
        try:
            asyncio.run(run_assistant())
        except KeyboardInterrupt:
            print("\nRestarting from main...")
            continue
        except Exception as e:
            print(f"\nCritical error occurred: {str(e)}")
            print("Attempting to restart...")
            continue
