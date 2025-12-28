import gradio as gr


def process_video(video):
    return 'results/result_voice.mp4'


iface = gr.Interface(
    fn=process_video,
    inputs=gr.Video(),
    outputs=gr.Video(),
)

iface.launch()
