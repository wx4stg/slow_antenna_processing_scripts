import argparse
from datetime import datetime, timedelta

import cv2
import ffmpeg
import numpy as np
import polars as pl
import scipy.signal
from scipy.interpolate import interp1d


# IRIG-B: 100 bits per frame, 1 frame per second, so each bit cell is 10 ms long.
# Every bit starts with a rising ("on-time") edge. The falling edge comes 2 ms (binary 0),
# 5 ms (binary 1), or 8 ms (position marker P) after it.
IRIG_BIT_PERIOD = 0.01
IRIG_FRAME_BITS = 100
IRIG_SYMBOL_FRACTIONS = (0.2, 0.5, 0.8) # Falling edge position within the bit cell for '0', '1', 'P'
IRIG_MARKER_POSITIONS = (0, 9, 19, 29, 39, 49, 59, 69, 79, 89, 99) # Pr, P1 ... P9, P0 (P0 is the first bit of the next frame's "PP")


def bcd(bits, weights):
    return sum(w for bit, w in zip(bits, weights) if bit == '1')


def decode_irig_frame(frame):
    # Decode a 100 symbol IRIG-B frame (frame[0] is the reference marker Pr). Returns None if the frame is invalid.
    # Position markers must be exactly where the standard says, and nowhere else
    if any((frame[i] == 'P') != (i in IRIG_MARKER_POSITIONS) for i in range(IRIG_FRAME_BITS)):
        return None
    seconds = bcd(frame[1:5], (1, 2, 4, 8)) + bcd(frame[6:9], (10, 20, 40))
    minutes = bcd(frame[10:14], (1, 2, 4, 8)) + bcd(frame[15:18], (10, 20, 40))
    hours = bcd(frame[20:24], (1, 2, 4, 8)) + bcd(frame[25:27], (10, 20))
    day_of_year = bcd(frame[30:34], (1, 2, 4, 8)) + bcd(frame[35:39], (10, 20, 40, 80)) + bcd(frame[40:42], (100, 200))
    year = bcd(frame[50:54], (1, 2, 4, 8)) + bcd(frame[55:59], (10, 20, 40, 80)) # IEEE 1344 extension, 2 digit year
    # Straight binary seconds of day, bits 80-88 and 90-97
    sbs = sum(2**i for i, bit in enumerate(frame[80:89] + frame[90:98]) if bit == '1')
    if seconds > 60 or minutes > 59 or hours > 23 or not (1 <= day_of_year <= 366):
        return None
    seconds_of_day = hours * 3600 + minutes * 60 + seconds
    # Some generators leave SBS disabled (all zeros). If it is present, it must agree with the BCD time.
    if (sbs != 0 or seconds_of_day == 0) and sbs != seconds_of_day:
        return None
    # IEEE 1344 time offset: bit 64 is the sign (1 = negative), bits 65-68 are binary hours, bit 70 adds a half hour.
    # IRIG time + offset = UTC. All zeros (no offset) if the generator is already sending UTC.
    offset_hours = bcd(frame[65:69], (1, 2, 4, 8)) + (0.5 if frame[70] == '1' else 0)
    if frame[64] == '1':
        offset_hours = -offset_hours
    return year, day_of_year, seconds_of_day, offset_hours


if __name__ == '__main__':
    # Set up argparse
    parser = argparse.ArgumentParser('Parse IRIG-B (DC level shift) time code from a video\'s audio track')
    parser.add_argument('-i', '--input', required=True, help='Path to the input video file')
    parser.add_argument('-c', '--output-csv', default=None, help='Path to output a CSV file of frame numbers and times')
    parser.add_argument('-s', '--sample-rate', default=48000, type=int, help='Audio sample rate') # 48 kHz is the native rate for most video cameras
    parser.add_argument('-y', '--year', default=None, type=int, help='Four digit year to use instead of the year encoded in the IRIG frames (use if the generator does not send IEEE 1344 years)')
    parser.add_argument('--gps-rollovers', default=1, type=int, help='Number of 1024-week GPS rollovers to add to the decoded date. Older receivers (e.g. Symmetricom XL-GPS) can report dates 1024 weeks in the past.')
    parser.add_argument('-o', '--output-video', help='Path to the output video file')
    parser.add_argument('-t', default=None, type=str, help='Static text to overlay on all frames')
    args = parser.parse_args()
    input_video = args.input
    sample_rate = args.sample_rate
    num_channels = 2 # this was originally an arg but the rest of this script is really not designed to handle mono audio

    # Run ffmpeg and capture raw PCM audio output
    print('Reading audio...')
    process = (
        ffmpeg.input(input_video)
        .output('pipe:', format='s16le', acodec='pcm_s16le', ac=num_channels, ar=sample_rate)
        .run(capture_stdout=True, capture_stderr=True)
    )

    # Convert raw bytes to NumPy array
    audio_array = np.frombuffer(process[0], dtype=np.int16).astype(float)

    # Reshape to (num_samples, num_channels)
    audio_array = audio_array.reshape(-1, num_channels)

    # The camera's audio input is AC coupled, so the DC level shift IRIG signal arrives as either a spike at each edge
    # (short coupling time constant) or a drooping square wave (long time constant), possibly riding on top of mains hum.
    # A zero-phase high pass filter removes the hum without moving the edges in time.
    edge_filter = scipy.signal.butter(4, 1000, 'highpass', fs=sample_rate, output='sos')
    audio_edges = scipy.signal.sosfiltfilt(edge_filter, audio_array, axis=0)

    # The IRIG channel is the one with edges in it. The other channel should be (nearly) silent.
    edge_energy = np.std(audio_edges, axis=0)
    if edge_energy[0] > edge_energy[1]:
        print('IRIG appears to be left channel')
        irig_edges = audio_edges[:, 0]
    else:
        print('IRIG appears to be right channel')
        irig_edges = audio_edges[:, 1]

    # Arrays of sample numbers and elapsed time since start of file
    sample_num = np.arange(audio_array.shape[0])
    sample_elapsed = sample_num / sample_rate


    # If the edges arrive as spikes, the high passed signal has one spike per edge, signed by the edge direction.
    # If they arrive as steps, high passing turns each step into a +/- doublet, so the derivative is needed to get one signed spike per edge.
    # Depending on the wiring, rising edges may be positive or negative spikes. Try every combination and keep the one that works.
    edge_candidates = {'spikes' : irig_edges, 'steps' : np.gradient(irig_edges)}
    min_spike_distance = int(sample_rate * 0.0015) # Adjacent edges are never closer than 2 ms
    # Rising (on-time) edges happen exactly every 10 ms, so the time between them is always a multiple of 10 ms.
    # Falling edges move around within the bit cell. Use this to tell which edge shape and polarity is the rising edge.
    def on_grid(spike_samples):
        # Mask of spikes whose time from the previous spike is within 0.5 ms of a multiple of the bit period
        bit_periods = np.diff(spike_samples / sample_rate) / IRIG_BIT_PERIOD
        return (np.abs(bit_periods - np.round(bit_periods)) < 0.05) & (np.round(bit_periods) >= 1)
    spikes = {}
    for edge_shape, edge_signal in edge_candidates.items():
        spike_height = np.percentile(np.abs(edge_signal), 99.9) / 2
        for polarity in (1, -1):
            spikes[edge_shape, polarity] = scipy.signal.find_peaks(polarity * edge_signal, height=spike_height, distance=min_spike_distance)[0]
    edge_shape, on_time_polarity = max(spikes, key=lambda candidate: np.mean(on_grid(spikes[candidate])) if len(spikes[candidate]) > 1 else 0)
    irig_edges = edge_candidates[edge_shape]
    print(f'IRIG edges appear as {edge_shape}, rising edges are {"positive" if on_time_polarity == 1 else "negative"}')
    rising_samples = spikes[edge_shape, on_time_polarity]
    # Keep only rising edges that line up with either neighbor, throwing away spurious spikes
    grid_mask = on_grid(rising_samples)
    rising_samples = rising_samples[np.append([False], grid_mask) | np.append(grid_mask, [False])]
    if len(rising_samples) < 2 * IRIG_FRAME_BITS:
        raise ValueError(f'Only found {len(rising_samples)} IRIG-B bit edges on a 10 ms grid. Is this a DC level shift IRIG-B signal?')
    rising_elapsed = sample_elapsed[rising_samples]

    # Not every rising edge is detected, so number each detected edge by the bit cell it belongs to...
    rising_bit_index = np.append([0], np.cumsum(np.round(np.diff(rising_elapsed) / IRIG_BIT_PERIOD))).astype(int)
    # ...and interpolate between detected edges to get the start of every bit cell. This also tracks drift in the camera's audio clock.
    bit_index = np.arange(rising_bit_index[-1] + 1)
    bit_start_elapsed = np.interp(bit_index, rising_bit_index, rising_elapsed)
    bit_periods = np.append(np.diff(bit_start_elapsed), IRIG_BIT_PERIOD)


    print('Digitizing IRIG stream...')
    # For each bit cell, the falling edge is whichever of the 2/5/8 ms positions has the strongest falling edge spike
    falling_signal = -on_time_polarity * irig_edges
    search_halfwidth = int(sample_rate * 0.0005)
    symbols = []
    for this_bit_start, this_bit_period in zip(bit_start_elapsed, bit_periods):
        candidate_samples = np.round((this_bit_start + this_bit_period * np.array(IRIG_SYMBOL_FRACTIONS)) * sample_rate).astype(int)
        if candidate_samples[-1] + search_halfwidth >= falling_signal.shape[0]:
            break # Bit cell runs off the end of the recording
        strengths = [np.max(falling_signal[c-search_halfwidth:c+search_halfwidth]) for c in candidate_samples]
        symbols.append('01P'[np.argmax(strengths)])
    symbols = ''.join(symbols)


    # Each frame starts at the second of two consecutive position markers (P0 of the previous frame, then Pr).
    # The rising edge of Pr is the on-time point for the second encoded in the frame.
    irig_times = []
    irig_elapsed = []
    for frame_start in range(1, len(symbols) - IRIG_FRAME_BITS + 1):
        if symbols[frame_start-1:frame_start+1] != 'PP':
            continue
        decoded = decode_irig_frame(symbols[frame_start:frame_start+IRIG_FRAME_BITS])
        if decoded is None:
            continue
        year, day_of_year, seconds_of_day, offset_hours = decoded
        if args.year is not None:
            year = args.year
        else:
            year = 2000 + year
        this_irig_time = (datetime(year, 1, 1) + timedelta(days=day_of_year-1, seconds=seconds_of_day, hours=offset_hours)
                          + timedelta(weeks=1024 * args.gps_rollovers))
        irig_times.append(this_irig_time)
        irig_elapsed.append(bit_start_elapsed[frame_start])


    # Keep only frames that agree with the rest of the recording, and drop duplicates
    irig_times = np.array(irig_times).astype('datetime64[ns]')
    irig_elapsed = np.array(irig_elapsed)
    # Time code minus elapsed time should be the same for every frame. Throw out any frame that disagrees by more than half a second.
    irig_start_times = irig_times - (irig_elapsed * 1e9).astype('timedelta64[ns]')
    median_start_time = np.sort(irig_start_times)[len(irig_start_times) // 2]
    consistent_mask = np.abs(irig_start_times - median_start_time) < np.timedelta64(500, 'ms')
    _, unique_indices = np.unique(irig_times[consistent_mask], return_index=True)
    unique_irig_times = irig_times[consistent_mask][unique_indices]
    actual_irig_elapsed = irig_elapsed[consistent_mask][unique_indices]
    print(f'Parsed {len(unique_irig_times)} unique IRIG frames with valid times')

    # Use ffmpeg to read the frame times from the video
    frame_elapsed_json = ffmpeg.probe(input_video, select_streams='v', show_entries='packet=pts_time')
    frame_elapsed = np.sort(np.array([packet['pts_time'] for packet in frame_elapsed_json['packets']], dtype=float))

    # Interpolate the IRIG times to the frame times
    tinterper = interp1d(actual_irig_elapsed, unique_irig_times.astype(float), fill_value='extrapolate')
    frame_absolute_times = tinterper(frame_elapsed).astype('datetime64[ns]')


    # Write the CSV if requested
    if args.output_csv is not None:
        print('Writing CSV...')
        pl.DataFrame({'frame' : np.arange(len(frame_absolute_times)), 'elapsed' : frame_elapsed, 'time' : frame_absolute_times}).write_csv(args.output_csv)

    # Overlay the times on the video if requested
    if args.output_video is not None:
        frame_texts = frame_absolute_times.astype(str)
        # Read the input video
        # The probe above already carries the stream info, so nothing needs to be decoded here.
        video_stream = next(s for s in frame_elapsed_json['streams'] if s['codec_type'] == 'video')
        frame_width, frame_height = int(video_stream['width']), int(video_stream['height'])
        fps_num, fps_den = video_stream['avg_frame_rate'].split('/')
        fps = int(fps_num) / int(fps_den)

        font, fontScale, lineThickness, lineType = cv2.FONT_HERSHEY_SIMPLEX, 1, 1, cv2.LINE_AA
        fontColor = (0, 0, 204, 255) # BGRA - the alpha channel is what lets ffmpeg composite this

        # Size the band from the widest line we will draw, so we pipe as few bytes as possible
        texts = list(frame_texts)
        (text_width, text_height), baseline = cv2.getTextSize(max(texts, key=len), font, fontScale, lineThickness)
        if args.t is not None:
            text_width = max(text_width, cv2.getTextSize(args.t, font, fontScale, lineThickness)[0][0])
        line_height = text_height + baseline + 10
        band_width = text_width + 20
        band_height = line_height * (2 if args.t is not None else 1) + 10

        # ffmpeg decodes the video, composites our band over it, and encodes - all internally
        # threaded. Only the band crosses into Python, so no full frame is ever copied here.
        video_in = ffmpeg.input(input_video)
        band_in = ffmpeg.input('pipe:', format='rawvideo', pix_fmt='bgra',
                               s=f'{band_width}x{band_height}', r=fps)
        composited = ffmpeg.overlay(video_in['v'], band_in, x=10, y=frame_height - band_height - 10,
                                    shortest=1, format='auto')
        ffmpeg_proc = (
            ffmpeg
            .output(composited, args.output_video, vcodec='libx264', preset='veryfast', crf=20,
                    pix_fmt='yuv420p', an=None) # an=None emits a bare -an, dropping the audio track
            .global_args('-loglevel', 'error')
            .overwrite_output()
            # stderr is deliberately left attached to the terminal: piping it while we write to
            # stdin risks filling ffmpeg's stderr buffer and deadlocking both processes.
            .run_async(pipe_stdin=True)
        )

        band = np.zeros((band_height, band_width, 4), dtype=np.uint8)
        for frame_index, text in enumerate(texts):
            print(f'Overlaying: {frame_index/len(texts)*100:.2f}%')
            band[:] = 0 # fully transparent background
            cv2.putText(band, text, (10, band_height - 10), font, fontScale, fontColor, lineThickness, lineType)
            if args.t is not None:
                cv2.putText(band, args.t, (10, band_height - 10 - line_height), font, fontScale, fontColor, lineThickness, lineType)
            ffmpeg_proc.stdin.write(band.tobytes())
        ffmpeg_proc.stdin.close()
        if ffmpeg_proc.wait() != 0:
            raise RuntimeError('ffmpeg failed while writing the overlay video')
