import logging
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes
import csv
from ultralytics import YOLO
import cv2
import numpy as np
import pandas as pd
from util import get_car, read_license_plate, write_csv
from sort.sort import *
from scipy.interpolate import interp1d
import ast
from collections import defaultdict, deque
from filterpy.kalman import KalmanFilter

logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    level=logging.INFO)

API_TOKEN = '8200184194:AAGfI-3Tb4WC66OFhqkUzwvcQoBfkNnglBY'

coco_model = YOLO('yolov8n.pt')
license_plate_detector = YOLO('./license_plate_model.pt')

pixels_per_meter = 50

def process_video(video_path):
    results = {}
    mot_tracker = Sort()
    cap = cv2.VideoCapture(video_path)
    frame_nmr = -1
    vehicles = [2, 3, 5, 7]
    ret = True

    while ret:
        frame_nmr += 1
        ret, frame = cap.read()
        if ret:

            results[frame_nmr] = {}
            # detect vehicles
            detections = coco_model(frame)[0]
            detections_ = []

            for detection in detections.boxes.data.tolist():
                x1, y1, x2, y2, score, class_id = detection
                if int(class_id) in vehicles:
                    detections_.append([x1, y1, x2, y2, score])

            # track vehicles
            track_ids = mot_tracker.update(np.asarray(detections_))

            # detect license plate
            license_plates = license_plate_detector(frame)[0]
            for license_plate in license_plates.boxes.data.tolist():
                x1, y1, x2, y2, score, class_id = license_plate

                xcar1, ycar1, xcar2, ycar2, car_id = get_car(license_plate, track_ids)

                if car_id != -1:
                    # crop license plate
                    license_plate_crop = frame[int(y1):int(y2), int(x1):int(x2), :]

                    # process license plate
                    license_plate_crop_gray = cv2.cvtColor(license_plate_crop, cv2.COLOR_BGR2GRAY)
                    _, license_plate_crop_thresh = cv2.threshold(license_plate_crop_gray, 64, 255, cv2.THRESH_BINARY_INV)

                    # read license plate number
                    license_plate_text, license_plate_text_score = read_license_plate(license_plate_crop_thresh)

                    if license_plate_text is not None:
                        results[frame_nmr][car_id] = {
                            'car': {'bbox': [xcar1, ycar1, xcar2, ycar2]},
                            'license_plate': {
                                'bbox': [x1, y1, x2, y2],
                                'text': license_plate_text,
                                'bbox_score': score,
                                'text_score': license_plate_text_score
                            }
                        }

    cap.release()
    write_csv(results, './test.csv')  # Сохранение результатов в CSV
    return results

def interpolate_bounding_boxes(data):
    # Extract necessary data columns from input data
    frame_numbers = np.array([int(row['frame_nmr']) for row in data])
    car_ids = np.array([int(float(row['car_id'])) for row in data])
    car_bboxes = np.array([list(map(float, row['car_bbox'][1:-1].split())) for row in data])
    license_plate_bboxes = np.array([list(map(float, row['license_plate_bbox'][1:-1].split())) for row in data])

    interpolated_data = []
    unique_car_ids = np.unique(car_ids)
    for car_id in unique_car_ids:

        frame_numbers_ = [p['frame_nmr'] for p in data if int(float(p['car_id'])) == int(float(car_id))]
        #print(frame_numbers_, car_id)

        # Filter data for a specific car ID
        car_mask = car_ids == car_id
        car_frame_numbers = frame_numbers[car_mask]
        car_bboxes_interpolated = []
        license_plate_bboxes_interpolated = []

        first_frame_number = car_frame_numbers[0]
        last_frame_number = car_frame_numbers[-1]

        for i in range(len(car_bboxes[car_mask])):
            frame_number = car_frame_numbers[i]
            car_bbox = car_bboxes[car_mask][i]
            license_plate_bbox = license_plate_bboxes[car_mask][i]

            if i > 0:
                prev_frame_number = car_frame_numbers[i-1]
                prev_car_bbox = car_bboxes_interpolated[-1]
                prev_license_plate_bbox = license_plate_bboxes_interpolated[-1]

                if frame_number - prev_frame_number > 1:
                    # Interpolate missing frames' bounding boxes
                    frames_gap = frame_number - prev_frame_number
                    x = np.array([prev_frame_number, frame_number])
                    x_new = np.linspace(prev_frame_number, frame_number, num=frames_gap, endpoint=False)
                    interp_func = interp1d(x, np.vstack((prev_car_bbox, car_bbox)), axis=0, kind='linear')
                    interpolated_car_bboxes = interp_func(x_new)
                    interp_func = interp1d(x, np.vstack((prev_license_plate_bbox, license_plate_bbox)), axis=0, kind='linear')
                    interpolated_license_plate_bboxes = interp_func(x_new)

                    car_bboxes_interpolated.extend(interpolated_car_bboxes[1:])
                    license_plate_bboxes_interpolated.extend(interpolated_license_plate_bboxes[1:])

            car_bboxes_interpolated.append(car_bbox)
            license_plate_bboxes_interpolated.append(license_plate_bbox)

        for i in range(len(car_bboxes_interpolated)):
            frame_number = first_frame_number + i
            row = {}
            row['frame_nmr'] = str(frame_number)
            row['car_id'] = str(car_id)
            row['car_bbox'] = ' '.join(map(str, car_bboxes_interpolated[i]))
            row['license_plate_bbox'] = ' '.join(map(str, license_plate_bboxes_interpolated[i]))

            if str(frame_number) not in frame_numbers_:
                # Imputed row, set the following fields to '0'
                row['license_plate_bbox_score'] = '0'
                row['license_number'] = '0'
                row['license_number_score'] = '0'
            else:
                # Original row, retrieve values from the input data if available
                original_row = [p for p in data if int(p['frame_nmr']) == frame_number and int(float(p['car_id'])) == int(float(car_id))][0]
                row['license_plate_bbox_score'] = original_row['license_plate_bbox_score'] if 'license_plate_bbox_score' in original_row else '0'
                row['license_number'] = original_row['license_number'] if 'license_number' in original_row else '0'
                row['license_number_score'] = original_row['license_number_score'] if 'license_number_score' in original_row else '0'

            interpolated_data.append(row)

    return interpolated_data

def draw_border(img, top_left, bottom_right, color=(0, 255, 0), thickness=10, line_length_x=200, line_length_y=200):
    x1, y1 = top_left
    x2, y2 = bottom_right

    cv2.line(img, (x1, y1), (x1, y1 + line_length_y), color, thickness)  # top-left
    cv2.line(img, (x1, y1), (x1 + line_length_x, y1), color, thickness)

    cv2.line(img, (x1, y2), (x1, y2 - line_length_y), color, thickness)  # bottom-left
    cv2.line(img, (x1, y2), (x1 + line_length_x, y2), color, thickness)

    cv2.line(img, (x2, y1), (x2 - line_length_x, y1), color, thickness)  # top-right
    cv2.line(img, (x2, y1), (x2, y1 + line_length_y), color, thickness)

    cv2.line(img, (x2, y2), (x2, y2 - line_length_y), color, thickness)  # bottom-right
    cv2.line(img, (x2, y2), (x2 - line_length_x, y2), color, thickness)

    return img

def visualize_results(results_path, pixels_per_meter, video_path):
    results = pd.read_csv(results_path)
    cap = cv2.VideoCapture(video_path)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter('./out.mp4', fourcc, fps, (width, height))

    license_plate = {}
    for car_id in np.unique(results['car_id']):
        max_ = np.amax(results[results['car_id'] == car_id]['license_number_score'])
        license_plate[car_id] = {
            'license_crop': None,
            'license_plate_number': results[(results['car_id'] == car_id) &
                                            (results['license_number_score'] == max_)]['license_number'].iloc[0]
        }
        cap.set(cv2.CAP_PROP_POS_FRAMES, results[(results['car_id'] == car_id) &
                                                 (results['license_number_score'] == max_)]['frame_nmr'].iloc[0])
        ret, frame = cap.read()

        x1, y1, x2, y2 = ast.literal_eval(results[(results['car_id'] == car_id) &
                                                  (results['license_number_score'] == max_)]['license_plate_bbox'].iloc[
                                              0].replace('[ ', '[').replace('   ', ' ').replace('  ', ' ').replace(' ',
                                                                                                                   ','))

        license_crop = frame[int(y1):int(y2), int(x1):int(x2), :]
        license_crop = cv2.resize(license_crop, (int((x2 - x1) * 400 / (y2 - y1)), 400))
        license_plate[car_id]['license_crop'] = license_crop



    frame_nmr = -1
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    coordinates = defaultdict(lambda: deque(maxlen=6))

    ret = True
    while ret:
        ret, frame = cap.read()
        frame_nmr += 1
        if ret:
            df_ = results[results['frame_nmr'] == frame_nmr]
            for row_indx in range(len(df_)):

                # visualize car
                car_x1, car_y1, car_x2, car_y2 = ast.literal_eval(
                    df_.iloc[row_indx]['car_bbox'].replace('[ ', '[').replace('   ', ' ').replace('  ', ' ').replace(' ', ','))
                draw_border(frame, (int(car_x1), int(car_y1)), (int(car_x2), int(car_y2)), (0, 255, 0), 10,
                            line_length_x=200, line_length_y=200)

                # visualize license plate
                x1, y1, x2, y2 = ast.literal_eval(
                    df_.iloc[row_indx]['license_plate_bbox'].replace('[ ', '[').replace('   ', ' ').replace('  ',
                                                                                                            ' ').replace(' ', ','))
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 10)

                # crop license plate
                license_number = license_plate[df_.iloc[row_indx]['car_id']]['license_plate_number']

                #H, W, _ = license_number.shape

                # save center
                center_y = int((car_y1 + car_y2) / 2)
                center_x = int((car_x1 + car_x2) / 2)
                coordinates[df_.iloc[row_indx]['car_id']].append((center_x, center_y))

                if len(coordinates[df_.iloc[row_indx]['car_id']]) >= 5:

                    prev_center_x, prev_center_y = coordinates[df_.iloc[row_indx]['car_id']][-5]
                    current_center_x, current_center_y = coordinates[df_.iloc[row_indx]['car_id']][-1]

                    pixel_distance = np.sqrt(
                        (current_center_x - prev_center_x) ** 2 + (current_center_y - prev_center_y) ** 2)
                    distance_in_meters = pixel_distance / pixels_per_meter
                    time = 5 / fps
                    speed = (distance_in_meters / time) * 3.6  # Перевод в км/ч

                    speed_text = f"Speed: {int(speed)} km/h"
                    cv2.putText(frame, speed_text, (int(car_x1), int(car_y1 - 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)


                # add license plate
                (text_width, text_height), _ = cv2.getTextSize(
                    license_number,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    2)

                cv2.putText(frame,
                            license_number,
                            (int((car_x2 + car_x1 - text_width) / 2), int(car_y1 - 70)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 0, 0),
                            2)

            out.write(frame)
            #frame = cv2.resize(frame, (1280, 720))

    cap.release()
    out.release()

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        'Отправьте мне видео для обработки и укажите параметр pixels_per_meter в формате: /pixels_per_meter 50'
    )

async def set_pixels_per_meter(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    global pixels_per_meter
    try:
        pixels_per_meter = float(context.args[0])
        await update.message.reply_text(
            f"Параметр pixels_per_meter установлен на {pixels_per_meter}. Теперь отправьте мне видео для обработки."
        )
    except (IndexError, ValueError):
        await update.message.reply_text(
            "Пожалуйста, укажите корректное значение параметра pixels_per_meter, например: /pixels_per_meter 50"
        )

async def video_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    file = await update.message.video.get_file()
    await file.download_to_drive('input_video.mp4')

    results = process_video('input_video.mp4')

    with open('test.csv', 'r') as file:
        reader = csv.DictReader(file)
        data = list(reader)

    interpolated_data = interpolate_bounding_boxes(data)

    header = ['frame_nmr', 'car_id', 'car_bbox', 'license_plate_bbox', 'license_plate_bbox_score', 'license_number',
              'license_number_score']
    with open('test_interpolated.csv', 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=header)
        writer.writeheader()
        writer.writerows(interpolated_data)

    visualize_results('test_interpolated.csv', pixels_per_meter, 'input_video.mp4')

    await update.message.reply_text("Обработка завершена. Результаты сохранены в 'out.mp4'.")
if __name__ == '__main__':
    app = ApplicationBuilder().token(API_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("pixels_per_meter", set_pixels_per_meter))
    app.add_handler(MessageHandler(filters.VIDEO, video_handler))
    app.run_polling()