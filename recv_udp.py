"""
Test script to receive UDP packets

Listens on a specified port and tries to read (unpack) TB packets.

"""
import argparse
import time
import logging
import socket

logging.basicConfig(format="%(levelname)s:%(asctime)s:%(name)s:%(message)s", datefmt="%H:%M:%S")

logger = logging.getLogger('PyTB')
logger.setLevel(logging.INFO)

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('port', type=int, help='Port to listen for UDP packets to')
    parser.add_argument('--timeout', type=int, default=30, help='Timeout length to wait for packets (in seconds).')
    parser.add_argument('--debug', action='store_true', help='Produce debug plots')
    parser.add_argument('--log', action='store_true', help='Store logging output to file.')

    args = parser.parse_args()

    filename = time.strftime("%Y%M%dT%H%M%S") + '.hdf5'

    if args.log: # log to file
        logger.addHandler(logging.FileHandler(filename.replace('.hdf5', '.log')))

    ## Set up UDP socket
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("", args.port))
    receiver.settimeout(30) # Time out (raises error) after not receiving anything for 30 s

    launch_time = time.time()
    n_packets = 0
    while True:
        try:
            raw_packet, sender_address = receiver.recvfrom(7066)
            # packet = read.parse_packet(raw_packet)
            n_packets += 1
        except TimeoutError:
            receiver.close()
            break

    logger.info(f'Received {n_packets} packets!')