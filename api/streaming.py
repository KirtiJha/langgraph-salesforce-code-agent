"""
Streaming implementation for Requirement Analyzer
=========================================================
This implementation captures and streams the actual reasoning steps
from the requirement analyzer process in real-time.
"""

from fastapi import Request
from starlette.responses import StreamingResponse
import json
import time
import asyncio
import logging
from datetime import datetime
import uuid
import inspect
from typing import List, Dict, Any, Optional, AsyncGenerator

from api.models import ErrorResponse, ProcessingMetrics

# Configure logger
logger = logging.getLogger(__name__)


class StreamingRequirementAnalyzer:
    """
    Enhanced RequirementAnalyzerAgent that captures and streams analysis steps
    """

    def __init__(self, base_analyzer, stream_callback):
        """
        Initialize with a base analyzer and a callback for streaming events

        Args:
            base_analyzer: The RequirementAnalyzerAgent instance
            stream_callback: Async function that will be called with progress events
        """
        self.base_analyzer = base_analyzer
        self.stream_callback = stream_callback
        self.llm_interface = None
        self.max_iterations = base_analyzer.max_iterations

        # Add tracking for current step - useful for heartbeats
        self.current_step = "initialization"
        self.last_update_time = time.time()
        self.progress_percentage = 0.0

        # Monkey patch the LLM interface methods to capture reasoning
        self._patch_llm_interface()

    def _patch_llm_interface(self):
        """Patch LLM interface methods to capture and stream reasoning"""
        self.llm_interface = self.base_analyzer.llm

        # Store original methods
        self._original_analyze_requirement = self.llm_interface.analyze_requirement
        self._original_evaluate_context = self.llm_interface.evaluate_context
        self._original_generate_tasks = self.llm_interface.generate_tasks
        self._original_create_final_analysis = self.llm_interface.create_final_analysis

        # Replace with streaming versions
        self.llm_interface.analyze_requirement = self._streaming_analyze_requirement
        self.llm_interface.evaluate_context = self._streaming_evaluate_context
        self.llm_interface.generate_tasks = self._streaming_generate_tasks
        self.llm_interface.create_final_analysis = self._streaming_create_final_analysis

    def _restore_llm_interface(self):
        """Restore original LLM interface methods"""
        if self.llm_interface:
            self.llm_interface.analyze_requirement = self._original_analyze_requirement
            self.llm_interface.evaluate_context = self._original_evaluate_context
            self.llm_interface.generate_tasks = self._original_generate_tasks
            self.llm_interface.create_final_analysis = (
                self._original_create_final_analysis
            )

    async def _streaming_analyze_requirement(self, requirement, supporting_docs):
        """Streaming version of analyze_requirement"""
        # Report that we're starting this step
        await self.stream_callback(
            {
                "step": "initial_analysis",
                "description": "Analyzing requirement and supporting documents",
                "progress_percentage": 10.0,
            }
        )

        # Call original method
        result = await self._original_analyze_requirement(requirement, supporting_docs)

        # Stream the results
        await self.stream_callback(
            {
                "step": "initial_analysis_complete",
                "description": "Initial requirement analysis complete",
                "progress_percentage": 20.0,
                "details": {
                    "requirement_summary": getattr(result, "requirement_summary", ""),
                    "key_components": getattr(result, "key_components", [])[:3],
                    "potential_code_areas": getattr(result, "potential_code_areas", [])[
                        :3
                    ],
                    "initial_queries": [
                        {
                            "collection": getattr(q, "collection_type", "unknown"),
                            "query": getattr(q, "query", ""),
                        }
                        for q in getattr(result, "initial_queries", [])[:3]
                    ],
                },
            }
        )

        return result

    async def _streaming_evaluate_context(
        self, requirement, current_context, analysis_so_far, newly_retrieved_count=0
    ):
        """Streaming version of evaluate_context"""
        # Get current iteration from analysis steps
        context_evals = [
            s
            for s in analysis_so_far.get("analysis_steps", [])
            if s.get("step", "").startswith("context_evaluation_")
        ]
        iteration = len(context_evals)

        # Calculate progress percentage based on iteration
        base_percentage = 30.0
        progress_per_iteration = 15.0
        progress_percentage = base_percentage + (iteration * progress_per_iteration)
        progress_percentage = min(progress_percentage, 70.0)  # Cap at 70%

        # Report that we're starting this step
        await self.stream_callback(
            {
                "step": f"context_evaluation_{iteration}",
                "description": f"Evaluating if we have enough information (Iteration {iteration+1})",
                "progress_percentage": progress_percentage,
                "details": {
                    "context_size": len(current_context),
                    "iteration": iteration + 1,
                    "max_iterations": self.max_iterations,
                },
            }
        )

        # Call original method
        result = await self._original_evaluate_context(
            requirement, current_context, analysis_so_far, newly_retrieved_count
        )

        # Extract and stream the reasoning
        is_sufficient = getattr(result, "is_sufficient", False)
        reasoning = getattr(result, "reasoning", "No reasoning provided")
        missing_info = getattr(result, "missing_information", [])
        next_retrievals = [
            {
                "collection": getattr(r, "collection", "unknown"),
                "query": getattr(r, "query", ""),
            }
            for r in getattr(result, "next_retrievals", [])[:3]
        ]

        # Stream the evaluation results
        await self.stream_callback(
            {
                "step": f"context_evaluation_{iteration}_complete",
                "description": f"Context evaluation complete: {'Sufficient' if is_sufficient else 'Insufficient'} information",
                "progress_percentage": progress_percentage + 5.0,
                "details": {
                    "is_sufficient": is_sufficient,
                    "reasoning": (
                        reasoning[:300] + "..." if len(reasoning) > 300 else reasoning
                    ),
                    "missing_information": missing_info[:3],
                    "next_retrievals": next_retrievals,
                },
            }
        )

        return result

    async def _streaming_generate_tasks(self, requirement, retrieved_context, analysis):
        """Streaming version of generate_tasks"""
        # Report that we're starting this step
        await self.stream_callback(
            {
                "step": "task_generation",
                "description": "Generating development tasks based on analysis",
                "progress_percentage": 75.0,
                "details": {
                    "context_size": len(retrieved_context),
                    "analysis_steps": len(analysis.get("steps", [])),
                },
            }
        )

        # Intercept the original method to add intermediate updates
        try:
            # Get access to the internal task generation method
            original_task_gen_method = self.base_analyzer.llm._generate_task_details
            current_task = 0
            total_tasks = 0

            # Define a wrapper to monitor task generation progress
            async def task_gen_wrapper(*args, **kwargs):
                nonlocal current_task, total_tasks

                # If we're generating a new task, update the counter
                current_task += 1

                # Send a progress update
                progress = 75.0 + (current_task / max(total_tasks, 1)) * 10.0
                await self.stream_callback(
                    {
                        "step": f"task_detail_generation_{current_task}",
                        "description": f"Generating details for task {current_task}/{total_tasks}",
                        "progress_percentage": min(progress, 84.0),
                        "details": {
                            "current_task": current_task,
                            "total_tasks": total_tasks,
                        },
                    }
                )

                # Call the original method
                result = await original_task_gen_method(*args, **kwargs)

                # Send a completion update
                await self.stream_callback(
                    {
                        "step": f"task_detail_generation_{current_task}_complete",
                        "description": f"Completed details for task {current_task}/{total_tasks}",
                        "progress_percentage": min(progress + 0.5, 84.5),
                        "details": {
                            "current_task": current_task,
                            "total_tasks": total_tasks,
                            "task_title": getattr(result, "title", "Unknown task"),
                        },
                    }
                )

                return result

            # Patch the task generation method
            self.base_analyzer.llm._generate_task_details = task_gen_wrapper

            # Intercept the task outline method to set total tasks
            original_outline_method = self.base_analyzer.llm._generate_task_outlines

            async def outline_wrapper(*args, **kwargs):
                nonlocal total_tasks

                # Call original method
                result = await original_outline_method(*args, **kwargs)

                # Update total tasks
                total_tasks = len(result)
                await self.stream_callback(
                    {
                        "step": "task_outlines_generated",
                        "description": f"Generated outlines for {total_tasks} tasks",
                        "progress_percentage": 77.0,
                        "details": {
                            "total_tasks": total_tasks,
                        },
                    }
                )

                return result

            # Patch the outline method
            self.base_analyzer.llm._generate_task_outlines = outline_wrapper

            # Call original method
            tasks = await self._original_generate_tasks(
                requirement, retrieved_context, analysis
            )

            # Restore original methods
            self.base_analyzer.llm._generate_task_details = original_task_gen_method
            self.base_analyzer.llm._generate_task_outlines = original_outline_method

        except Exception as e:
            logger.error(f"Error in streaming task generation: {e}")
            # Fallback to original method if our wrapper fails
            tasks = await self._original_generate_tasks(
                requirement, retrieved_context, analysis
            )

        # Stream task generation results
        await self.stream_callback(
            {
                "step": "task_generation_complete",
                "description": f"Generated {len(tasks)} development tasks",
                "progress_percentage": 85.0,
                "details": {
                    "task_count": len(tasks),
                    "task_preview": [
                        {
                            "id": task.task_id,
                            "title": task.title,
                            "complexity": task.estimated_complexity,
                        }
                        for task in tasks[:3]
                    ],
                },
            }
        )

        return tasks

    async def _streaming_create_final_analysis(
        self, requirement, supporting_docs, retrieved_context, tasks, analysis_steps
    ):
        """Streaming version of create_final_analysis"""
        # Report that we're starting this step
        await self.stream_callback(
            {
                "step": "final_analysis",
                "description": "Creating final comprehensive analysis",
                "progress_percentage": 90.0,
                "details": {
                    "task_count": len(tasks),
                    "context_size": len(retrieved_context),
                },
            }
        )

        # Call original method
        result = await self._original_create_final_analysis(
            requirement, supporting_docs, retrieved_context, tasks, analysis_steps
        )

        # Stream final analysis results
        await self.stream_callback(
            {
                "step": "final_analysis_complete",
                "description": "Final analysis complete",
                "progress_percentage": 95.0,
                "details": {
                    "requirement_summary": (
                        result.requirement_summary[:200] + "..."
                        if len(result.requirement_summary) > 200
                        else result.requirement_summary
                    ),
                    "key_components_count": len(result.key_components),
                    "tasks_count": len(result.tasks),
                },
            }
        )

        return result

    async def analyze_requirement(self, requirement_text, supporting_docs, selected_model=None):
        """Run the full analysis with streaming updates"""
        try:
            # Record start time for metrics
            start_time = time.time()
            start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

            # Initialize with a starting message
            await self.stream_callback(
                {
                    "step": "initialization",
                    "description": "Initializing requirement analysis",
                    "progress_percentage": 5.0,
                }
            )

            # Run the actual analysis using the base analyzer
            # All patched methods will call the stream_callback
            result = await self.base_analyzer.analyze_requirement(
                requirement_text=requirement_text, 
                supporting_docs=supporting_docs,
                selected_model=selected_model
            )

            # Convert result to serializable format
            tasks = [
                {
                    "task_id": task.task_id,
                    "title": task.title,
                    "description": task.description,
                    "affected_files": task.affected_files,
                    "implementation_details": task.implementation_details,
                    "references": task.references,
                    "estimated_complexity": task.estimated_complexity,
                }
                for task in result.tasks
            ]

            analysis_result = {
                "requirement_summary": result.requirement_summary,
                "key_components": result.key_components,
                "tasks": tasks,
                "missing_information": result.missing_information,
                "assumptions": result.assumptions,
            }

            # Calculate metrics
            end_time = time.time()
            end_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
            execution_time = end_time - start_time if "start_time" in locals() else 0

            metrics = {
                "cache_hits": 0,
                "cache_misses": 0,
                "parallel_operations": 0,
                "average_processing_time": 0,
                "execution_time": execution_time,
                "start_time": (
                    start_datetime if "start_datetime" in locals() else end_datetime
                ),
                "end_time": end_datetime,
            }

            # Final completion update with full analysis and metrics
            await self.stream_callback(
                {
                    "step": "complete",
                    "description": "Analysis complete",
                    "progress_percentage": 100.0,
                    "analysis": analysis_result,  # Include the full analysis
                    "metrics": metrics,  # Include the metrics
                    "done": True,  # Mark as done
                }
            )

            # Log the structure of the final event for debugging
            logger.info(
                "Final event sent from analyze_requirement with keys: step, description, progress_percentage, analysis, metrics, done"
            )
            logger.info(
                f"Analysis result has keys: {analysis_result.keys() if analysis_result else 'None'}"
            )

            # Restore original methods
            self._restore_llm_interface()

            return result

        except Exception as e:
            # Report the error
            logger.error(f"Error in streaming analyzer: {str(e)}")
            await self.stream_callback(
                {
                    "step": "error",
                    "description": f"Error during analysis: {str(e)}",
                    "progress_percentage": None,
                    "details": {"error": str(e)},
                }
            )

            # Restore original methods
            self._restore_llm_interface()

            # Re-raise to be handled by the caller
            raise


async def stream_analysis_handler(request, analyzer, requirement_text, supporting_docs, selected_model=None):
    """
    Handler for streaming analysis with server-sent events

    Args:
        request: FastAPI request object
        analyzer: The RequirementAnalyzerAgent instance
        requirement_text: The requirement text to analyze
        supporting_docs: List of supporting documents

    Returns:
        StreamingResponse: A FastAPI streaming response
    """
    start_time = time.time()
    start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

    # Queue for communicating between the analyzer and the event generator
    event_queue = asyncio.Queue()

    # Flag to track if we've sent the final result
    final_result_sent = False

    # Create a monitor for connection state
    connection_alive = True

    # Flag to keep track of whether analysis task has completed
    analysis_complete = False

    # Store last heartbeat time to enforce regular updates
    last_heartbeat_time = time.time()

    # Monitor task to ensure connection stays alive with regular updates
    async def connection_monitor():
        nonlocal last_heartbeat_time, connection_alive

        # Monitor while connection is alive and analysis not complete
        while connection_alive and not analysis_complete:
            current_time = time.time()
            time_since_last_heartbeat = current_time - last_heartbeat_time

            # If more than 10 seconds without an update, send a heartbeat
            if time_since_last_heartbeat > 10:
                logger.info(
                    f"Monitor: {time_since_last_heartbeat:.1f}s since last heartbeat, sending interim update"
                )

                # Create a heartbeat event
                heartbeat = {
                    "type": "heartbeat",
                    "content": "Processing your requirement analysis...",
                    "done": False,
                    "timestamp": datetime.now().isoformat(),
                    "elapsed_seconds": int(current_time - start_time),
                    "status": "active-monitoring",
                    "details": {
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "elapsed_formatted": f"{int((current_time-start_time)//60)}m {int((current_time-start_time)%60)}s",
                        "current_step": getattr(
                            streaming_analyzer, "current_step", "processing"
                        ),
                        "progress": getattr(
                            streaming_analyzer, "progress_percentage", 0
                        ),
                    },
                }

                # Queue the heartbeat
                await event_queue.put(heartbeat)
                last_heartbeat_time = current_time

            # Sleep briefly before checking again
            await asyncio.sleep(2)

    # Callback function for the streaming analyzer
    async def stream_callback(progress_data):
        # Update heartbeat time when we get a real update
        nonlocal last_heartbeat_time
        last_heartbeat_time = time.time()

        # Determine the event type based on the step
        event_type = "progress"
        is_complete = False

        # Update streaming analyzer state to track current step
        # This helps heartbeats provide better information
        if "step" in progress_data:
            streaming_analyzer.current_step = progress_data["step"]

        if (
            "progress_percentage" in progress_data
            and progress_data["progress_percentage"] is not None
        ):
            streaming_analyzer.progress_percentage = progress_data[
                "progress_percentage"
            ]

        # Update last update time
        streaming_analyzer.last_update_time = time.time()

        # Check if this is the final "complete" step
        if progress_data["step"] == "complete":
            event_type = "result"
            is_complete = True
            logger.info("Final analysis complete - sending result event")

            # Enhanced logging for the complete event
            logger.info(f"Complete event data: {progress_data.keys()}")
            if "analysis" in progress_data:
                logger.info(
                    f"Analysis keys: {progress_data['analysis'].keys() if progress_data['analysis'] else 'None'}"
                )

            # Special handling for the complete event - make sure analysis is at the top level
            event_data = {
                "type": event_type,
                "content": f"Step: {progress_data['step']} - {progress_data['description']}",
                "done": is_complete,
                "details": progress_data,
                # Ensure analysis and metrics are at the top level for the final event
                "analysis": progress_data.get("analysis"),
                "metrics": progress_data.get("metrics"),
            }

            # Extra logging of the final event data structure
            logger.info(f"Final event data structure: {event_data.keys()}")
            logger.info(f"Analysis present at root level: {'analysis' in event_data}")
            logger.info(f"Analysis present in details: {'analysis' in progress_data}")
        else:
            # Standard event structure for progress updates
            event_data = {
                "type": event_type,
                "content": f"Step: {progress_data['step']} - {progress_data['description']}",
                "done": is_complete,
                "details": progress_data,
            }

        logger.info(
            f"Queueing event: {progress_data['step']} - {progress_data['description']} as {event_type}"
        )
        await event_queue.put(event_data)

    # Create the streaming analyzer
    streaming_analyzer = StreamingRequirementAnalyzer(analyzer, stream_callback)

    # Start the analysis in a separate task
    analysis_task = asyncio.create_task(
        streaming_analyzer.analyze_requirement(requirement_text, supporting_docs, selected_model)
    )

    # Start the connection monitor task
    monitor_task = asyncio.create_task(connection_monitor())

    # Generator function to yield events
    async def generate():
        nonlocal last_heartbeat_time, final_result_sent, connection_alive, analysis_complete

        # Start the monitor task
        monitor_task = asyncio.create_task(connection_monitor())

        try:
            logger.info("Stream generator started")
            # Keep yielding events until the analysis is complete
            while True:
                # Wait for the next event with a shorter timeout for more frequent heartbeats
                try:
                    # Use a shorter timeout to send more frequent heartbeats
                    event = await asyncio.wait_for(event_queue.get(), timeout=15.0)
                    logger.info(f"Yielding event: {event['type']}")

                    # Update the last heartbeat time whenever we send any event
                    last_heartbeat_time = time.time()

                    # Format as SSE event - ensure proper format for all events with event type
                    sse_event = f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"

                    logger.info(f"Sending SSE event: {event['type']}")
                    logger.debug(f"SSE formatted data: {sse_event[:100]}...")
                    yield sse_event

                    # If this is the final event, process the analysis result
                    if event.get("done", False):
                        final_result_sent = True
                        break

                except asyncio.TimeoutError:
                    # Skip generating a new final result if we've already sent one
                    if final_result_sent:
                        logger.info(
                            "Timeout but final result already sent, sending heartbeat"
                        )
                        # Just send another heartbeat to keep the connection alive
                        heartbeat = {
                            "type": "heartbeat",
                            "content": "Analysis complete, streaming connection maintained",
                            "done": False,
                            "timestamp": datetime.now().isoformat(),
                            "status": "completed",
                        }
                        yield f"event: heartbeat\ndata: {json.dumps(heartbeat)}\n\n"
                        continue  # Continue the loop to maintain the connection

                    # Check if analysis task is done
                    if analysis_task.done():
                        # Get the result or exception
                        try:
                            result = analysis_task.result()
                            logger.info(
                                "Analysis task completed, preparing final result"
                            )

                            # Convert analysis result to response format
                            tasks = [
                                {
                                    "task_id": task.task_id,
                                    "title": task.title,
                                    "description": task.description,
                                    "affected_files": task.affected_files,
                                    "implementation_details": task.implementation_details,
                                    "references": task.references,
                                    "estimated_complexity": task.estimated_complexity,
                                }
                                for task in result.tasks
                            ]

                            analysis_result = {
                                "requirement_summary": result.requirement_summary,
                                "key_components": result.key_components,
                                "tasks": tasks,
                                "missing_information": result.missing_information,
                                "assumptions": result.assumptions,
                            }

                            # Calculate metrics
                            end_time = time.time()
                            end_datetime = datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S.%f"
                            )
                            execution_time = end_time - start_time

                            metrics = {
                                "cache_hits": 0,
                                "cache_misses": 0,
                                "parallel_operations": 0,
                                "average_processing_time": 0,
                                "execution_time": execution_time,
                                "start_time": start_datetime,
                                "end_time": end_datetime,
                            }

                            # Send final response
                            final_response = {
                                "type": "result",
                                "content": "Analysis complete",
                                "done": True,
                                "details": {
                                    "step": "complete",
                                    "description": "Analysis complete",
                                    "progress_percentage": 100.0,
                                },
                                "analysis": analysis_result,
                                "metrics": metrics,
                            }

                            logger.info(
                                "Sending final result event via timeout handler"
                            )
                            logger.info(
                                f"Final event structure: {final_response.keys()}"
                            )
                            logger.info(
                                f"Analysis present at root level: {'analysis' in final_response}"
                            )

                            # Set flag that we've sent the final result
                            final_result_sent = True
                            analysis_complete = True

                            # Send the final result
                            yield f"event: result\ndata: {json.dumps(final_response)}\n\n"
                            break

                        except Exception as e:
                            # Send error response
                            error_msg = {
                                "type": "error",
                                "content": f"Error during analysis: {str(e)}",
                                "done": True,
                            }
                            yield f"data: {json.dumps(error_msg)}\n\n"
                            break
                    else:
                        # Analysis is still running, send a heartbeat with task inspection
                        current_time = datetime.now()
                        elapsed_time = time.time() - start_time

                        # Check the status of the analysis task to provide better heartbeat info
                        task_status = "running"
                        progress_data = {}

                        # Try to inspect the task or analyzer state for better information
                        try:
                            # Check if we can get the current step from the analyzer
                            if hasattr(streaming_analyzer, "current_step"):
                                progress_data["current_step"] = (
                                    streaming_analyzer.current_step
                                )

                            # If we've been running for more than 2 minutes, suggest we're in a long-running task
                            if elapsed_time > 120:
                                task_status = "processing-complex-task"

                        except Exception:
                            pass  # Ignore errors in heartbeat status detection

                        heartbeat = {
                            "type": "heartbeat",
                            "content": "Processing your requirement analysis...",
                            "done": False,
                            "timestamp": current_time.isoformat(),
                            "elapsed_seconds": int(elapsed_time),
                            "status": task_status,
                            "details": {
                                "timestamp": current_time.strftime("%H:%M:%S"),
                                "elapsed_formatted": f"{int(elapsed_time//60)}m {int(elapsed_time%60)}s",
                                **progress_data,
                            },
                        }
                        logger.info(f"Sending heartbeat at {elapsed_time:.1f}s elapsed")
                        yield f"event: heartbeat\ndata: {json.dumps(heartbeat)}\n\n"

            # Wait for the analysis task to complete if it hasn't already
            if not analysis_task.done():
                try:
                    result = await analysis_task

                    # Convert analysis result to response format
                    tasks = [
                        {
                            "task_id": task.task_id,
                            "title": task.title,
                            "description": task.description,
                            "affected_files": task.affected_files,
                            "implementation_details": task.implementation_details,
                            "references": task.references,
                            "estimated_complexity": task.estimated_complexity,
                        }
                        for task in result.tasks
                    ]

                    analysis_result = {
                        "requirement_summary": result.requirement_summary,
                        "key_components": result.key_components,
                        "tasks": tasks,
                        "missing_information": result.missing_information,
                        "assumptions": result.assumptions,
                    }

                    # Calculate metrics
                    end_time = time.time()
                    end_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
                    execution_time = end_time - start_time

                    metrics = {
                        "cache_hits": 0,
                        "cache_misses": 0,
                        "parallel_operations": 0,
                        "average_processing_time": 0,
                        "execution_time": execution_time,
                        "start_time": start_datetime,
                        "end_time": end_datetime,
                    }

                    # Send final response
                    final_response = {
                        "type": "result",
                        "content": "Analysis complete",
                        "done": True,
                        "details": {
                            "step": "complete",
                            "description": "Analysis complete",
                            "progress_percentage": 100.0,
                        },
                        "analysis": analysis_result,
                        "metrics": metrics,
                    }

                    logger.info("Sending final result event")
                    logger.info(f"Final event structure: {final_response.keys()}")
                    logger.info(
                        f"Analysis present at root level: {'analysis' in final_response}"
                    )
                    yield f"event: result\ndata: {json.dumps(final_response)}\n\n"

                except Exception as e:
                    # Send error response
                    error_msg = {
                        "type": "error",
                        "content": f"Error during analysis: {str(e)}",
                        "done": True,
                    }
                    yield f"data: {json.dumps(error_msg)}\n\n"

        except Exception as e:
            # Handle any exceptions in the generator
            logger.error(f"Error in event generator: {str(e)}")
            error_msg = {
                "type": "error",
                "content": f"Stream error: {str(e)}",
                "done": True,
            }
            yield f"data: {json.dumps(error_msg)}\n\n"

            # Cancel the analysis task if it's still running
            if not analysis_task.done():
                analysis_task.cancel()
        finally:
            # Mark as complete to stop the monitor
            analysis_complete = True
            connection_alive = False

            # Cancel the monitor task if needed
            if not monitor_task.done():
                try:
                    monitor_task.cancel()
                    await asyncio.wait_for(monitor_task, timeout=2.0)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    pass
                except Exception as e:
                    logger.error(f"Error cancelling monitor task: {e}")

            logger.info("Stream generator completed")

    # Return streaming response
    logger.info("Starting SSE stream response")
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "Content-Type": "text/event-stream",
            "Transfer-Encoding": "chunked",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type",
        },
    )
