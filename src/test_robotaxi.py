"""Test script for RobotaxiEnv with vehicle dynamics."""
import jax
import argparse
from pathlib import Path

# For video saving
try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False
    print("Warning: imageio not installed. Video saving will be disabled.")
    print("Install with: pip install imageio")

from env.robotaxi import RobotaxiEnv
from utils.renderer import PygameFrontend
from utils.autoreset import AutoResetWrapper


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Test RobotaxiEnv with manual controls')
    parser.add_argument('--save_video', action='store_true', help='Save video of manual control')
    parser.add_argument('--video_dir', type=str, default='videos', help='Directory to save videos')
    parser.add_argument('--video_filename', type=str, default='manual_control_stage1.gif', help='Output video filename')
    parser.add_argument('--map_id', type=int, default=1, help='Map ID (0, 1, or 2)')
    return parser.parse_args()


def main():
    args = parse_args()
    
    key = jax.random.PRNGKey(0)
    env_params, init_state = RobotaxiEnv.init_params(
        key=key,
        map_id=args.map_id,
        max_steps=1000,
        discretization_scale=1,
        path_length=100,
        fps=60,
        perception_radius=5.0,
        num_ray_sensors=32,
    )

    env = AutoResetWrapper(RobotaxiEnv, env_params, init_state)

    # Test renderer
    frontend = PygameFrontend(env, env_params, init_state, eval_mode=False)
    print("Starting RobotaxiEnv renderer...")
    print("Controls:")
    print("  W/UP: Accelerate forward")
    print("  S/DOWN: Accelerate backward")
    print("  A/LEFT: Steer right")
    print("  D/RIGHT: Steer left")
    
    video_path = None
    if args.save_video:
        if not HAS_IMAGEIO:
            print("Warning: imageio not installed. Cannot save videos.")
            print("Install with: pip install imageio")
            args.save_video = False
        else:
            video_dir = Path(args.video_dir)
            video_dir.mkdir(parents=True, exist_ok=True)
            video_path = video_dir / args.video_filename
            print(f"Video will be saved to: {video_path}")
            print("Press ESC or close window when done to save the video.")
    
    # Store frames for video
    frames_buffer = []
    
    # Modify run loop to capture frames
    import pygame
    
    # Get pygame objects from frontend
    screen = frontend.screen
    clock = frontend.clock
    
    while frontend.running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                frontend.running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    frontend.running = False

        action = frontend.handle_keys()
        frontend.current_action = action

        frontend.obs, frontend.state, _, _, frontend.info = env.step(
            frontend.key, frontend.state, action, env_params
        )

        frontend.draw()
        
        # Save frame if recording video
        if args.save_video and HAS_IMAGEIO:
            try:
                # Convert pygame surface to numpy array
                frame = pygame.surfarray.array3d(screen)
                # Transpose from (width, height, channels) to (height, width, channels)
                frame = frame.transpose(1, 0, 2)
                # Ensure frame is uint8 (required by imageio)
                frame = frame.astype('uint8')
                frames_buffer.append(frame)
            except Exception as e:
                print(f"Warning: Failed to capture frame: {e}")
        
        clock.tick(60)
    
    pygame.quit()
    
    # Save video if recording
    if args.save_video and HAS_IMAGEIO and len(frames_buffer) > 0 and video_path is not None:
        print(f"\nSaving video to {video_path}...")
        try:
            # Save frames as GIF (works without ffmpeg backend)
            imageio.mimsave(
                str(video_path),
                frames_buffer,
                fps=30,  # GIF works better with lower FPS
                loop=0,  # Loop infinitely
            )
            print(f"Video saved successfully as GIF!")
        except Exception as e:
            print(f"Error saving video: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()

