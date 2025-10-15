# TODO
# 1. Make more config variables like completion logging db name and parameters to log, gcp bucket for completion and all
# 2. Make translation streaming, keep this in config. Thing is we want a switch in the config for splitting either at punctuation or length
# 3. Add saving of artifacts like input audio, input image and output audio to a gcp bucket.
# 4. Add more logs to the database like the timings for the rest of the operations, the input query and all.
# 5. completion_uid a unqiue id for all searches provided by the XR team.
"""
1. search_id
2. search_results
3. output of the vllm
4. output of translation model (allam / yehia) / output text
5. version of the vector db we are using
6. input audio
7. input image
8. output audio
"""

from logging_config import get_logger, configure_root_logger

logger = get_logger(__name__)

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Depends, BackgroundTasks, Header, status
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from typing import Optional, List, Union, AsyncGenerator, Callable, Any, Dict
from pydantic import BaseModel, Field
import uvicorn
import os
import base64
import asyncio
import httpx # Added for making async requests
import sqlalchemy
from sqlalchemy.ext.asyncio import AsyncConnection
from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech
from google.cloud import texttospeech
from google.cloud.storage import Client as GCSClient
from google.cloud import secretmanager
import re
import time
import json
from datetime import datetime, timezone
from PIL import Image
import io

from config_loader import config_loader
from config_model import FullModel
from database import initialize_database, shutdown_database, get_db_connection
import database

gcs_client = GCSClient()

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Application startup initiated.")

    logger.info("Application startup: performing initial configuration load...")
    await config_loader._load_from_source()
    settings = config_loader.get_settings()
    
    # --- Step 2: Set up logging using the centralized function ---
    configure_root_logger(log_level=settings.LOG_LEVEL)

    logger.info("Initializing Google Cloud clients...")
    app.state.stt_client = SpeechClient()
    app.state.tts_client = texttospeech.TextToSpeechClient()

    logger.info("Application startup: performing database initialization...")
    await initialize_database(settings.DATABASE)

    logger.info("Application startup: starting background config refresh task.")
    asyncio.create_task(config_loader.run_periodic_reload(settings.REFRESH_INTERVAL))

    logger.info("Application startup complete.")
    
    yield

    logger.info("Application shutdown: cleaning up resources...")
    await shutdown_database()
    logger.info("Shutdown complete.")

# Create a FastAPI app instance
app = FastAPI(
    title="Multi-Modal Input API",
    description="An API to accept files and parameters, returning a static or streaming text response.",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

class PipelineError(Exception):
    """Base exception for pipeline-related errors."""
    pass

class TranslationAPIError(PipelineError):
    """Raised when the Translation API call fails."""
    pass

class TTSAPIError(PipelineError):
    """Raised when the Text-to-Speech API call fails."""
    pass

class VectorSearchError(Exception):
    """Base exception for vector search related errors."""
    pass

class ASRInstance(BaseModel):
    """
    Defines the structure for a single prediction request instance.
    It accepts any extra fields and passes them to the transcribe function.
    """
    audio_bytes: str = Field(..., description="Base64 encoded string of the audio file.")
    # --- Generation Parameters with Defaults ---
    language: str | None = Field(default="ar", description="Language of the audio (e.g., 'en'). If None, it will be auto-detected.")
    beam_size: int = Field(default=1, description="Number of beams for decoding.")
    vad_filter: bool = Field(default=True, description="Enable Voice Activity Detection to filter out silence.")
    vad_parameters: dict | None = Field(default=None)
    repetition_penalty: float = Field(default=1.0)
    log_prob_threshold: float | None = Field(default=-1.0)
    no_speech_threshold: float = Field(default=0.3)
    compression_ratio_threshold: float = Field(default=1.5)
    condition_on_previous_text: bool = Field(default=False)
    max_new_tokens: int | None = Field(default=None)
    temperature: Union[float, List[float]] = Field(default=0.0, description="Temperature for sampling. Can be a single float or a list of floats.")

    class Config:
        """Allow the model to accept extra fields not explicitly defined."""
        extra = "allow"

class ASRPredictionRequest(BaseModel):
    """The overall request structure that Vertex AI sends."""
    instances: list[ASRInstance]

# --- Helper Function for Base64 Encoding ---
async def to_base64(file: UploadFile) -> str:
    """
    Reads an UploadFile and returns its content as a Base64 encoded string.
    """
    if not file:
        return None
    # contents = await file.read()
    return base64.b64encode(file).decode('utf-8')

async def asr_model_request(payload, settings):
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(settings.ASR_MODEL_URL, json=payload, timeout=30.0)
            response.raise_for_status()
            return response.json()
    except Exception as e:
        logger.error(f"Error from ASR model API: {str(e)}.", exc_info=True)
        raise HTTPException(status_code=400, detail=f"Error from ASR model API: {str(e)}.")
        
def get_current_settings() -> FullModel:
    """
    This is the dependency function. 
    It simply returns the config object from our loader's memory.
    """
    return config_loader.get_settings()

# --- API key dependency ---
async def validate_api_key(
    x_api_key: Optional[str] = Header(None),
    settings: FullModel = Depends(get_current_settings),
):
    if not x_api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing API key")

    secret_path = settings.APP_API_KEY_SECRET_NAME  # full GCP resource path

    client = secretmanager.SecretManagerServiceClient()
    secret = client.access_secret_version(name=secret_path).payload.data.decode("UTF-8")

    if x_api_key != secret:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid API key")

    return True

def get_stt_client() -> SpeechClient:
    return app.state.stt_client

def get_tts_client() -> texttospeech.TextToSpeechClient:
    return app.state.tts_client

async def perform_vector_search(
    embedding: list[float], 
    conn: AsyncConnection,
    settings: FullModel,
    log_data: Dict
) -> str:
    """
    Performs a vector similarity search in the database.

    Args:
        embedding: A list of floats representing the query vector.
        conn: An active SQLAlchemy async database connection.

    Returns:
        A single string containing the combined content of the most similar
        chunks, or an empty string if no results are found or an error occurs.
    """
    # 1. Validate Input
    if not embedding:
        logger.warning("perform_vector_search called with an empty embedding.")
        return ""

    try:
        # 2. Define the Parameterized SQL Query
        # We use the cosine distance operator (<=>). 1 - (distance) gives us similarity.
        # A named parameter `:vector` is used to prevent SQL injection.
        columns_get = ", ".join(settings.VECTOR_SEARCH_COLUMNS_RETRIEVE)

        search_query = sqlalchemy.text(
            f"""
            SELECT {columns_get}, {settings.VECTOR_SEARCH_EMBEDDING_COLUMN} {settings.VECTOR_SEARCH_DISTANCE_METRIC} '{embedding}'::vector as distance
            FROM {settings.VECTOR_SEARCH_TABLE}
            ORDER BY distance ASC
            LIMIT {settings.VECTOR_SEARCH_TOPK}
            """
        )

        # 3. Execute the Query Asynchronously
        # The vector is passed safely as a parameter.
        result = await conn.execute(search_query)
        
        # 4. Fetch and Process Results
        # .scalars().all() is an efficient way to get all values from the first column.
        rows = result.fetchall()
        
        if not rows:
            logger.info("Vector search successful, but no matching documents were found.")
            return ""
        
        # Create a list of dict chunks
        all_columns = settings.VECTOR_SEARCH_COLUMNS_RETRIEVE + ["distance"]
        list_chunks = []
        for row in rows:
            dict_row = {all_columns[i]: row[i] for i in range(len(row))}
            dict_row["id"] = str(dict_row["id"])
            list_chunks.append(dict_row)
        log_data["vector_search_results"] = json.dumps(list_chunks)

        text = ""
        for i_, chunk in enumerate(list_chunks, start=1):
            text += f"""Chunk {i_}:\n{chunk['content']}\n\n"""
        text = text.strip()

        logger.info(f"Vector search successful. Retrieved {len(rows)} context chunks.")

        return text

    except Exception as e:
        error_message = f"Vector search & context creation failed: {e}"
        logger.error(error_message, exc_info=True)
        raise VectorSearchError(error_message) from e

async def log_pipeline_results(log_data: dict, settings: FullModel):
    """
    A background task to log performance metrics to AlloyDB after the stream is complete.
    """
    output_audio_bytes = log_data.get("output_audio_bytes")
    input_image_bytes = log_data.get("input_image_bytes")
    input_audio_bytes = log_data.get("input_audio_bytes")
    header = get_wav_header()
    output_audio_bytes = header + output_audio_bytes
    
    if output_audio_bytes:
        output_audio_path = f"{settings.COMPLETION_GCS_CONFIG.OUTPUT_PATH}/audio/{log_data['completion_id']}.wav"
        log_data["output_audio_path"] = await upload_to_gcs(
            output_audio_bytes, output_audio_path, settings.COMPLETION_GCS_CONFIG.BUCKET_NAME
        )

    if input_image_bytes:
        for k, image_bytes in enumerate(input_image_bytes):
            image_path = f"{settings.COMPLETION_GCS_CONFIG.INPUT_PATH}/images/{log_data['completion_id']}_{k}.jpg"
            log_data["input_image_path"] += await upload_to_gcs(
                image_bytes, image_path, settings.COMPLETION_GCS_CONFIG.BUCKET_NAME
            ) + ";" # Use a separator for multiple images

    if input_audio_bytes:
        audio_path = f"{settings.COMPLETION_GCS_CONFIG.INPUT_PATH}/audio/{log_data['completion_id']}.wav"
        log_data["input_audio_path"] = await upload_to_gcs(
            input_audio_bytes, audio_path, settings.COMPLETION_GCS_CONFIG.BUCKET_NAME
        )

    if isinstance(log_data.get("translation_output"), list):
        log_data["translation_output"] = " ".join(log_data["translation_output"])

    if not database.engine:
        logger.error("Database engine not initialized. Cannot log pipeline results.", exc_info=True)
        return

    log_query = sqlalchemy.text(
        f"""
        INSERT INTO {settings.COMPLETION_TABLE_CONFIG.TABLE_NAME} (
            timestamp,
            user_id,
            session_id,
            completion_id,
            user_query,
            input_image_path,
            input_audio_path,
            output_audio_path,
            transcription_text,
            vector_search_results,
            vector_index_name,
            vllm_output,
            translation_output,
            exception_details,
            transcription_duration_ms,
            embedding_duration_ms,
            vector_search_duration_ms,
            vllm_duration_ms,
            tts_duration_ms,
            translation_duration_ms,
            total_api_call_duration_ms,
            time_to_first_audio_byte_ms
        ) 
        VALUES (
            :timestamp,
            :user_id,
            :session_id,
            :completion_id,
            :user_query,
            :input_image_path,
            :input_audio_path,
            :output_audio_path,
            :transcription_text,
            :vector_search_results,
            :vector_index_name,
            :vllm_output,
            :translation_output,
            :exception_details,
            :transcription_duration_ms,
            :embedding_duration_ms,
            :vector_search_duration_ms,
            :vllm_duration_ms,
            :tts_duration_ms,
            :translation_duration_ms,
            :total_pipeline_duration_ms,
            :time_to_first_audio_byte_ms
        )
        """
    )
    try:
        async with database.engine.begin() as conn:
            await conn.execute(log_query, log_data)
        logger.info(f"Successfully logged pipeline metrics for session {log_data['session_id']}.")
    except Exception:
        logger.error(f"Failed to log pipeline metrics for session {log_data['session_id']}.", exc_info=True)

async def upload_to_gcs(
    file_bytes: bytes, 
    destination_path: str,
    bucket_name: str,
) -> str:
    """
    Uploads a file (in bytes) to a GCS bucket asynchronously.

    Args:
        file_bytes: The file content as bytes.
        destination_path: The full path for the file in the bucket (e.g., "inputs/audio/xyz.wav").
        bucket_name: The name of the GCS bucket.
    
    Returns:
        The GCS URI of the uploaded file (e.g., "gs://your-bucket/path/to/file").
    """
    try:
        logger.info(f"Uploading file to gs://{bucket_name}/{destination_path}...")
        bucket = gcs_client.bucket(bucket_name)
        blob = bucket.blob(destination_path)
        
        # The async upload method
        blob.upload_from_string(file_bytes)
        
        file_path = f"gs://{bucket_name}/{destination_path}"
        logger.info(f"Successfully uploaded file to {file_path}")
        return file_path
    except Exception:
        logger.error(f"Failed to upload file to GCS bucket '{bucket_name}'.", exc_info=True)
        return "" # Return empty string on failure

async def call_translation_api(text_to_translate: str, settings: FullModel) -> str:
    """
    Calls the translation API.
    Logs and re-raises a custom exception on failure.
    """
    messages = [
        {
            "role": "system",
            "content": settings.TRANSLATION_MODEL_CONFIG.SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": settings.TRANSLATION_MODEL_CONFIG.USER_PROMPT.format(text=text_to_translate)
        }
    ]

    payload = {
        "messages": messages,
        "stream": settings.TRANSLATION_MODEL_CONFIG.STREAM,
        "max_completion_tokens": settings.TRANSLATION_MODEL_CONFIG.MAX_COMPLETION_TOKENS,
        "temperature": settings.TRANSLATION_MODEL_CONFIG.TEMPERATURE,
        "presence_penalty": settings.TRANSLATION_MODEL_CONFIG.PRESENCE_PENALTY,
        "frequency_penalty": settings.TRANSLATION_MODEL_CONFIG.FREQUENCY_PENALTY
    }

    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(settings.TRANSLATION_MODEL_CONFIG.MODEL_URL, json=payload, timeout=10.0)
            response.raise_for_status()
            return response.json().get("response", "")
    except (httpx.RequestError, httpx.HTTPStatusError) as e:
        # Log the full error with traceback at the source
        error_message = f"Translation API request failed: {e}"
        logger.error(error_message, exc_info=True)
        # Raise a custom exception to be handled by the caller
        raise TranslationAPIError(error_message) from e

async def call_streaming_tts_api(text_for_speech: str, settings: FullModel, tts_client: texttospeech.TextToSpeechClient) -> AsyncGenerator[bytes, None]:
    """
    Calls the Google Cloud streaming TTS API and yields audio chunks in real-time.
    This function bridges the synchronous Google library with our async application.
    """
    # An asyncio.Queue will act as a thread-safe, async-compatible buffer
    audio_queue = asyncio.Queue()
    # A sentinel object to signal the end of the stream from the sync thread
    END_OF_STREAM = object()

    def _sync_tts_stream_worker(text: str, callback: Callable[[Any], None]):
        """
        This synchronous function contains the blocking Google library code.
        It will be executed in a separate thread and use a callback to send data back.
        """
        try:
            streaming_config = texttospeech.StreamingSynthesizeConfig(
                voice=texttospeech.VoiceSelectionParams(
                    language_code=settings.GCP_TTS_LANG_CODE, name=settings.GCP_TTS_VOICE_NAME
                )
            )
            
            def request_generator(text_to_speak: str):
                yield texttospeech.StreamingSynthesizeRequest(streaming_config=streaming_config)
                yield texttospeech.StreamingSynthesizeRequest(
                    input=texttospeech.StreamingSynthesisInput(text=text_to_speak)
                )

            # This is a blocking call that yields responses as they arrive
            responses = tts_client.streaming_synthesize(request_generator(text))
            
            for response in responses:
                if response.audio_content:
                    # Instead of appending to a list, we call the callback
                    # for each chunk immediately.
                    callback(response.audio_content)

        except Exception as e:
            # If an error occurs in the thread, put the exception in the queue
            callback(e)
        finally:
            # When the stream is finished, signal the end
            callback(END_OF_STREAM)

    try:
        # Start the synchronous worker in a separate thread
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None, # Use the default thread pool executor
            _sync_tts_stream_worker, 
            text_for_speech, 
            lambda chunk: loop.call_soon_threadsafe(audio_queue.put_nowait, chunk)
        )
        
        # Asynchronously retrieve chunks from the queue and yield them
        while True:
            chunk = await audio_queue.get()
            if chunk is END_OF_STREAM:
                break
            if isinstance(chunk, Exception):
                raise chunk
            
            yield chunk

    except Exception as e:
        error_message = f"Google Cloud streaming TTS API request failed: {e}"
        logger.error(error_message, exc_info=True)
        raise TTSAPIError(error_message) from e
    
def add_space_before_punctuation(text: str) -> str:
    """
    Ensures there's a single space before any trailing sentence-ending punctuation.
    Handles English and Arabic punctuation. e.g., "Hello!!" -> "Hello !!"
    """
    # This regex finds optional whitespace (\s*) followed by one or more
    # punctuation marks ([.!?؟]+) at the end of the string ($).
    # It replaces whatever it finds with a single space followed by the punctuation.
    return re.sub(r"(\s*)([.!?؟]+)$", r" \2", text.strip()).strip()

def get_wav_header(sample_rate: int = 24000, channels: int = 1, bits_per_sample: int = 16) -> bytes:
    """
    Generates a 44-byte WAV header for a raw PCM audio stream.
    For streaming, both size fields are set to a max placeholder value.
    """
    # RIFF chunk descriptor
    header = b'RIFF'
    # ChunkSize: Set to max value (placeholder) for streaming.
    # THIS IS THE CORRECTED LINE.
    header += (0xFFFFFFFF).to_bytes(4, 'little')
    header += b'WAVE'

    # fmt sub-chunk (this part was already correct)
    header += b'fmt '
    header += (16).to_bytes(4, 'little')
    header += (1).to_bytes(2, 'little')
    header += channels.to_bytes(2, 'little')
    header += sample_rate.to_bytes(4, 'little')
    byte_rate = sample_rate * channels * bits_per_sample // 8
    header += byte_rate.to_bytes(4, 'little')
    block_align = channels * bits_per_sample // 8
    header += block_align.to_bytes(2, 'little')
    header += bits_per_sample.to_bytes(2, 'little')

    # data sub-chunk
    header += b'data'
    # Subchunk2Size (data size): Also set to max value (placeholder).
    header += (0xFFFFFFFF).to_bytes(4, 'little')
    
    return header

async def processing_pipeline_generator(
    vllm_payload: dict, 
    log_data: dict,
    settings: FullModel,
    tts_client: texttospeech.TextToSpeechClient
) -> AsyncGenerator[bytes, None]:
    """
    Orchestrates the VLLM->Translate->TTS pipeline.

    This pipeline is "fail-fast": an exception in any stage will terminate the entire stream.
    It collects granular timing for each stage and records the total duration.
    """
    sentences_to_translate_q = asyncio.Queue()
    audio_chunks_q = asyncio.Queue()
    output_audio_chunks = []
    first_audio_byte = True

    # --- Task 1: VLLM Producer ---
    async def _vllm_producer():
        sentence_buffer = ""
        start_time = time.perf_counter()
        try:
            async with httpx.AsyncClient() as client:
                async with client.stream("POST", settings.VLLM_MODEL_URL, json=vllm_payload, timeout=60.0) as response:
                    response.raise_for_status()
                    async for chunk in response.aiter_text():
                        log_data["vllm_output"] += chunk
                        sentence_buffer += chunk
                        # Use regex to find sentence boundaries (., !, ?)
                        while (match := re.search(r'(.*?[.!?])', sentence_buffer)):
                            sentence = match.group(1).strip()
                            if sentence:
                                await sentences_to_translate_q.put(sentence)
                            sentence_buffer = sentence_buffer[match.end():]
        except (httpx.RequestError, httpx.HTTPStatusError) as e:
            logger.error(f"Fatal error in VLLM stream: {e}", exc_info=True)
            # Re-raise to make the task fail, triggering the fail-fast mechanism
            raise
        finally:
            end_time = time.perf_counter()
            log_data["vllm_duration_ms"] = (end_time - start_time) * 1000
            if sentence_buffer.strip():
                await sentences_to_translate_q.put(sentence_buffer.strip())
            # Signal the end of the sentence stream
            await sentences_to_translate_q.put(None)

    # --- Task 2: Translation and TTS Consumer ---
    async def _translation_tts_consumer():
        # Accumulators for timing
        total_translation_time_ms = 0
        total_tts_time_ms = 0
        while True:
            sentence = await sentences_to_translate_q.get()
            if sentence is None:
                # Store final accumulated times
                log_data["translation_duration_ms"] = total_translation_time_ms
                log_data["tts_duration_ms"] = total_tts_time_ms
                # Propagate the "end of stream" signal
                await audio_chunks_q.put(None)
                break
            
            # Note: No try/except here. An exception from the helpers below
            # will cause this task to fail, which is caught by the main generator.
            
            # Time the translation call
            start_trans = time.perf_counter()
            translated_text = await call_translation_api(sentence, settings)
            total_translation_time_ms += (time.perf_counter() - start_trans) * 1000
            
            if translated_text:
                log_data["translation_output"].append(translated_text.strip())
                # if translated_text[-1].isspace():
                #     log_data["translation_output"] = log_data["translation_output"] + translated_text
                # else:
                #     log_data["translation_output"] = log_data["translation_output"] + " " + translated_text
                formatted_text_for_tts = add_space_before_punctuation(translated_text)
                logger.info(f"Formatted for TTS: '{formatted_text_for_tts}'")

                # Time the full streaming TTS generation for the sentence
                start_tts = time.perf_counter()
                async for audio_chunk in call_streaming_tts_api(formatted_text_for_tts, settings, tts_client):
                    if audio_chunk:
                        await audio_chunks_q.put(audio_chunk)
                total_tts_time_ms += (time.perf_counter() - start_tts) * 1000

    # --- Main Generator Logic: Orchestration and Monitoring ---
    producer_task = asyncio.create_task(_vllm_producer())
    consumer_task = asyncio.create_task(_translation_tts_consumer())
    tasks = {producer_task, consumer_task}

    try:
        yield get_wav_header()

        if settings.ADD_SILENCE_START is True:
            # 2. NEW: Define and send a short chunk of silence.
            # This gives the client's audio player time to initialize.
            sample_rate = 24000  # 24kHz
            bits_per_sample = 16 # 16-bit
            channels = 1         # Mono
            silence_duration_s = 0.2  # 200 milliseconds

            byte_rate = sample_rate * channels * bits_per_sample // 8
            num_silent_bytes = int(byte_rate * silence_duration_s)
            silent_chunk = b'\x00' * num_silent_bytes
            
            yield silent_chunk

        # --- MODIFIED: The Main Orchestration Loop ---
        # The loop now continues as long as there are tasks running OR the final queue has items.
        while tasks or not audio_chunks_q.empty():
            # We still wait on running tasks and the queue
            watch_list = list(tasks) + [asyncio.create_task(audio_chunks_q.get())]
            
            done, pending = await asyncio.wait(
                watch_list, return_when=asyncio.FIRST_COMPLETED
            )
            
            # Cancel any pending `get()` tasks that we don't need anymore
            for p_task in pending:
                if p_task not in tasks:
                    p_task.cancel()

            for task in done:
                if task in tasks: # A producer/consumer task finished
                    if task.exception():
                        raise task.exception() # Fail-fast
                    tasks.remove(task)
                else: # The audio_chunks_q.get() task finished
                    audio_chunk = task.result()
                    if audio_chunk is None:
                        # End of stream signal received, we can stop waiting for audio
                        # but we let the loop continue to wait for tasks to finish
                        continue
                    if first_audio_byte is True:
                        log_data["time_to_first_audio_byte_ms"] = (time.perf_counter() - log_data["start_time"]) * 1000
                        first_audio_byte = False
                    output_audio_chunks.append(audio_chunk)
                    yield audio_chunk
    finally:
        # This cleanup block remains the same and is critical
        log_data["output_audio_bytes"] = b"".join(output_audio_chunks)
        end_time = time.perf_counter()
        log_data["total_pipeline_duration_ms"] = (end_time - log_data["start_time"]) * 1000
        logger.info(f"Total pipeline duration: {log_data['total_pipeline_duration_ms']:.2f} ms")
        for task in tasks:
            task.cancel()
        await asyncio.gather(producer_task, consumer_task, return_exceptions=True)

    # try:
    #     # Sending WAV Header
    #     yield get_wav_header()

    #     # This loop monitors for new audio chunks OR for a task failure
    #     while not all(task.done() for task in tasks):
    #         # Wait for either an audio chunk or for a task to complete (or fail)
    #         done, pending = await asyncio.wait(
    #             [asyncio.create_task(audio_chunks_q.get())] + tasks,
    #             return_when=asyncio.FIRST_COMPLETED
    #         )
            
    #         for task in done:
    #             if task in tasks: # A producer/consumer task finished
    #                 if task.exception():
    #                     # A task failed. Raise its exception to stop the entire pipeline.
    #                     raise task.exception()
    #                 # If it finished cleanly, remove it from the list to watch
    #                 tasks.remove(task)
    #             else: # The audio_chunks_q.get() task finished
    #                 audio_chunk = task.result()
    #                 if audio_chunk is None:
    #                     return # Graceful end of stream
    #                 output_audio_chunks.append(audio_chunk)
    #                 yield audio_chunk
    # finally:
    #     # This block runs when the stream is finished OR if an error occurred.
    #     log_data["output_audio_bytes"] = b"".join(output_audio_chunks)
    #     end_time = time.perf_counter()
    #     log_data["total_pipeline_duration_ms"] = (end_time - log_data["start_time"]) * 1000
    #     logger.info(f"Total pipeline duration: {log_data['total_pipeline_duration_ms']:.2f} ms")
        
    #     # Clean up any remaining tasks on exit
    #     for task in tasks:
    #         task.cancel()
    #     await asyncio.gather(*tasks, return_exceptions=True)

def to_jpeg_base64_bytes(image_bytes: bytes) -> str:
    """Convert PNG bytes to JPEG base64 string."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        # Handle transparency
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            background = Image.new("RGB", img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[-1])
            img = background
        else:
            img = img.convert("RGB")

        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=100)
        buffer.seek(0)

        return base64.b64encode(buffer.read()).decode("utf-8")
    
async def get_image_format(image_bytes: bytes) -> str:
    try:
        # Open image from bytes
        with Image.open(io.BytesIO(image_bytes)) as img:
            img_format = img.format  # e.g., 'PNG', 'JPEG', 'BMP', etc.
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    return img_format.upper()

# --- Async wrapper ---
async def to_jpeg_base64_async(image_bytes: bytes) -> str:
    return await asyncio.to_thread(to_jpeg_base64_bytes, image_bytes)

# --- Health and Liveness Endpoints ---
@app.get("/home", tags=["Home Page"])
async def home(
    _ = Depends(validate_api_key)
):
    """Home page endpoint."""
    return {"status": "Hi! I am a Fast API based ROBO Application."}

# --- Health and Liveness Endpoints ---
@app.get("/health", tags=["Health & Liveness"])
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}

@app.get("/liveness", tags=["Health & Liveness"])
async def liveness_probe():
    """Liveness probe endpoint."""
    return {"status": "alive"}

@app.post("/test-asr-model", tags=["ASR Model Endpoint"])
async def test_asr_model(request: ASRPredictionRequest, settings: FullModel = Depends(get_current_settings)):
    """Endpoint to test if ASR model is working"""
    return await asr_model_request(request.model_dump(), settings)
    # try:
    #     async with httpx.AsyncClient() as client:
    #         response = await client.post(ASR_MODEL_URL, json=request.dict(), timeout=30.0)
    #         response.raise_for_status()
    #         return response.json()
    # except Exception as e:
    #     raise HTTPException(status_code=400, detail=f"Error from ASR model API: {str(e)}.")

# --- Main Query Endpoint ---
@app.post("/query", tags=["Core Functionality"])
async def process_query(
    # --- Form Parameters ---
    background_tasks: BackgroundTasks,
    stt_client: SpeechClient = Depends(get_stt_client),
    tts_client: texttospeech.TextToSpeechClient = Depends(get_tts_client),
    user_id: str = Form(..., description="A required string parameter."),
    session_id: str = Form(..., description="A required string parameter."),
    completion_id: str = Form(..., description="A required string for each interaction with the application"),
    user_query: str = Form(None, description="Optional if instead of audio we get a text query."),
    # stream: bool = Form(True, description="Set to true to receive a streaming response."),
    # asr_model_params: str = Form(None, description="Arguments to be sent to ASR Model"),

    vllm_system_prompt: str = Form(""),
    vllm_user_prompt: str = Form(""),
    translation_system_prompt: str = Form(""),
    translation_user_prompt: str = Form(""),
    text_streaming: str = Form("false"),  # Default False, sent as string from frontend
    get_context: str = Form("false"),  # Default False, sent as string from frontend
    
    # --- File Uploads ---
    video_file: Optional[UploadFile] = File(None, description="Optional video file (not processed, for future use)."),
    image_files: Optional[List[UploadFile]] = File(..., description="Optional list of image files."),
    audio_file: Optional[UploadFile] = File(..., description="Optional audio file."),
    
    # --- Dependency Injection ---
    _ = Depends(validate_api_key),
    settings: FullModel = Depends(get_current_settings),
    conn: AsyncConnection = Depends(get_db_connection)
):
    """
    Processes form data and files, returning either a single JSON object or a stream of raw text.
    """
    timestamp = datetime.now(timezone.utc).replace(microsecond=0)
    logger.info(f"Recieved request: User ID: {user_id}, Session ID: {session_id}, Completion ID: {completion_id} at {str(timestamp)}")

    log_data = {
        "start_time": time.perf_counter(),
        "timestamp": timestamp,
        "user_id": user_id,
        "session_id": session_id,
        "completion_id": completion_id,
        "user_query": user_query,
        "input_image_bytes": [],
        "input_audio_bytes": b"",
        "input_image_path": "",
        "input_audio_path": "",
        "output_audio_path": "",
        "transcription_text": "",
        "vector_search_results": "",
        "vector_index_name": settings.VECTOR_SEARCH_TABLE,
        "vllm_output": "",
        "translation_output": [],
        "exception_details": "",
        "transcription_duration_ms": 0.0,
        "embedding_duration_ms": 0.0,
        "vector_search_duration_ms": 0.0,
        "vllm_duration_ms": 0.0,
        "tts_duration_ms": 0.0,
        "translation_duration_ms": 0.0,
        "total_pipeline_duration_ms": 0.0,
        "time_to_first_audio_byte_ms": 0.0
    }

    try:
        # Setting some variables
        if vllm_system_prompt.strip():
            settings.VLLM_CONFIG.system_prompt = vllm_system_prompt.strip()
        if vllm_user_prompt.strip():
            settings.VLLM_CONFIG.user_prompt = vllm_user_prompt.strip()
        if translation_system_prompt.strip():
            settings.TRANSLATION_MODEL_CONFIG.SYSTEM_PROMPT = translation_system_prompt.strip()
        if translation_user_prompt.strip():
            settings.TRANSLATION_MODEL_CONFIG.USER_PROMPT = translation_user_prompt.strip()
        if text_streaming.strip().lower() == "true":
            settings.TEXT_STREAMING = "true"
        else:
            settings.TEXT_STREAMING = "false"
        if get_context.strip().lower() == "true":
            settings.GET_CONTEXT = "true"
        else:
            settings.GET_CONTEXT = "false"

        # --- Process Files into Base64 ---
        logger.info("Loading image files...")
        image_base64_list = []
        if image_files:
            for i, image_file in enumerate(image_files):
                if not image_file.content_type.startswith('image/'):
                    logger.error(f"Invalid file type for image: {image_file.content_type}.", exc_info=True)
                    raise HTTPException(status_code=400, detail=f"Invalid file type for image: {image_file.content_type}.")
                image_bytes = await image_file.read()
                img_format = await get_image_format(image_bytes)
                if img_format not in ["JPEG", "JPG"]:
                    image_base64 = await to_jpeg_base64_async(image_bytes)
                else:
                    image_base64 = await to_base64(image_bytes)
                logger.info(f"Input image format: {img_format}")
                image_base64_list.append(image_base64)
                log_data["input_image_bytes"].append(image_bytes)
        logger.info("Successfully loaded image files.")

        logger.info("Checking if user text query is provided...")
        if user_query is None or user_query.strip() == "":
            logger.info("User text query is not provided, will perform audio transcription.")
            if audio_file and not audio_file.content_type.startswith('audio/'):
                logger.error(f"Invalid file type for audio: {audio_file.content_type}.", exc_info=True)
                raise HTTPException(status_code=400, detail=f"Invalid file type for audio: {audio_file.content_type}.")
            
            #### CODE FOR CUSTOM TRAINED WHISPER MODEL START ####
            # audio_base64 = await to_base64(audio_file)
            
            # --- Performing validation of asr_model_args ---
            # asr_config = settings.ASR_CONFIG.model_dump()
            # asr_config["audio_bytes"] = audio_base64
            # asr_payload = {
            #     "instances": [
            #         asr_config
            #     ]
            # }
                
            # asr_model_response = await asr_model_request(asr_payload)
            
            # logger.info(f"Successfully transcribed Audio to Arabic text. Result: {asr_model_response['predictions'][0]['transcription']}")
            #### CODE FOR CUSTOM TRAINED WHISPER MODEL END ####
        
            #### CODE FOR GOOGLE ASR MODEL START ####
            try:
                stt_config = cloud_speech.RecognitionConfig(
                    auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),
                    language_codes=[settings.GCP_STT_LANG_CODE],
                    model=settings.GCP_STT_MODEL_NAME,
                )

                audio_content = await audio_file.read()
                log_data["input_audio_bytes"] = audio_content
                await audio_file.seek(0)

                request = cloud_speech.RecognizeRequest(
                    recognizer=f"projects/{settings.PROJECT_ID}/locations/{settings.GCP_STT_REGION}/recognizers/{settings.GCP_STT_RECOGNIZER}",
                    config=stt_config,
                    content=audio_content,
                )
                transcription_start_time = time.perf_counter()
                gcp_stt_response = stt_client.recognize(request=request)
                log_data["transcription_duration_ms"] = (time.perf_counter() - transcription_start_time) * 1000
                asr_model_response = ""
                for result in gcp_stt_response.results:
                    asr_model_response += result.alternatives[0].transcript
                    logger.info(f"GCP STT Transcript: {result.alternatives[0].transcript}")
                log_data["transcription_text"] = asr_model_response

                logger.info(f"GCP STT Complete Response: {asr_model_response}")
                logger.info(f"Audio transcription complete.")
            except Exception as e:
                logger.error(f"Error calling GCP STT API: {e}", exc_info=True)
                raise HTTPException(status_code=400, detail=f"Error from GCP STT API: {str(e)}.")
        else:
            asr_model_response = user_query
            logger.info("User text query is provided. Will use that for the request.")
            #### CODE FOR GOOGLE ASR MODEL END ####

        #### CODE FOR CALLING EMBEDDING MODEL START ####
        logger.info("Starting to perform embedding of text.")
        embedding_model_payload = {
            "text": asr_model_response
        }

        try:
            embedding_start_time = time.perf_counter()
            async with httpx.AsyncClient() as client:
                embedding_model_response = await client.post(settings.EMBEDDING_MODEL_URL, json=embedding_model_payload, timeout=5.0)
                embedding_model_response.raise_for_status()
                # Assuming the downstream service returns JSON with a 'text' field
                embedding_model_response = embedding_model_response.json()["embedding"]
            log_data["embedding_duration_ms"] = (time.perf_counter() - embedding_start_time) * 1000
            logger.info("Successfully performed embedding of text.")
        except httpx.RequestError as e:
            logger.error(f"Error calling Embedding Model API: {e}", exc_info=True)
            raise HTTPException(status_code=400, detail=f"Error from Embedding Model API: {str(e)}.")
        #### CODE FOR CALLING EMBEDDING MODEL END ####

        #### CODE FOR GETTING DOCS FROM ALLOY DB USING VECTOR SEARCH AND CREATING CONTEXT START ####
        logger.info("Starting to get relevant documents from vector database.")
        vector_search_start_time = time.perf_counter()
        retrieved_context = await perform_vector_search(embedding_model_response, conn, settings, log_data)
        log_data["vector_search_duration_ms"] = (time.perf_counter() - vector_search_start_time) * 1000
        logger.info("Successfully retrieved relevant documents from vector database.")
        #### CODE FOR GETTING DOCS FROM ALLOY DB USING VECTOR SEARCH AND CREATING CONTEXT END ####

        #### CODE FOR CALLING VLLM START ####
        logger.info("Starting to create input data for vision large language model.")
        image_content = [
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{image_base64_list[i]}"
                }
            } for i in range(len(image_base64_list))
        ]

        messages = [
            {
                "role": "system",
                "content": settings.VLLM_CONFIG.system_prompt
            },
            {
                "role": "user",
                "content": image_content + [
                    {
                        "type": "text",
                        "text": settings.VLLM_CONFIG.user_prompt.format(text = retrieved_context, query = asr_model_response)
                    }
                ]
            }
        ]

        vllm_payload = {
            "messages": messages,
            "stream": settings.VLLM_CONFIG.stream,
            "max_completion_tokens": settings.VLLM_CONFIG.max_completion_tokens,
            "temperature": settings.VLLM_CONFIG.temperature,
            "presence_penalty": settings.VLLM_CONFIG.presence_penalty,
            "frequency_penalty": settings.VLLM_CONFIG.frequency_penalty
        }

        logger.info("Successfully created input data for vision large language model.")

        # try:
        #     async with httpx.AsyncClient() as client:
        #         async with client.stream("POST", settings.VLLM_MODEL_URL, json=vllm_payload, timeout=30.0) as response:
        #             response.raise_for_status() # Raise an error for bad responses (4xx or 5xx)
        #             async for chunk in response.aiter_text():
        #                 yield chunk # Yield each piece of text as it arrives
        # except httpx.RequestError as e:
        #     logger.error(f"Error calling VLLM API: {e}", exc_info=True)
        #     raise HTTPException(status_code=400, detail=f"Error from VLLM API: {str(e)}.")
        #### CODE FOR CALLING VLLM END ####

        # Schedule the database logging to run *after* the response is fully sent.
        logger.info("Starting logging background task to run at end of the request.")
        background_tasks.add_task(log_pipeline_results, log_data=log_data, settings=settings)
        logger.info("Successfully started logging background task.")
        
        # --- 4. Return the Streaming Response ---
        # The generator is started, and the audio stream begins to flow to the client.
        # The media type should match the output of your TTS. Google's streaming
        # TTS defaults to raw LINEAR16 audio, often sent with a WAV header.
        # For simplicity, we assume the client can handle the raw audio stream.
        logger.info("Sending input to vision large language model.")
        return StreamingResponse(
            processing_pipeline_generator(vllm_payload, log_data, settings, tts_client),
            media_type="audio/wav" 
        )
    
    except Exception as e:
        end_time = time.perf_counter()
        log_data["total_pipeline_duration_ms"] = (end_time - log_data["start_time"]) * 1000
        logger.error(f"Pipeline terminated with an error: {e}.\nTotal duration: {log_data['total_pipeline_duration_ms']:.2f} ms", exc_info=True)
        # Re-raise the original HTTPException so FastAPI sends the correct error response
        raise HTTPException(
            status_code=500, 
            detail=f"An internal error occurred during the request: {str(e)}."
        )

# --- Running the Application ---
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 1234))
    uvicorn.run(app, host="0.0.0.0", port=port)
